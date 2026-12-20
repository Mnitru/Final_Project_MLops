"""Link MLflow runs to the exact code (Git) and data (DVC) that produced them.

Every run gets these tags:
    git_commit, git_branch, git_dirty    -> the code
    data_raw_md5                         -> the raw dataset version (md5 in data/raw/*.dvc)
    data_processed_md5                   -> the prepared split (md5 in dvc.lock), when known
    dvc_exp_name, dvc_exp_baseline       -> set when the run comes from `dvc exp run`
If the tracking server cannot be reached, runs go to a local SQLite store instead.
"""

from __future__ import annotations

import logging
import os
import subprocess
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip()


# Tracked files that DVC itself rewrites while it runs: the lock file, the git-tracked metrics
# and the .gitignore files it keeps next to the outputs (any .gitignore below the root). Their
# changes say nothing about the code or parameters of a run, so they do not make the tree "dirty".
PIPELINE_WRITTEN = ("dvc.lock", "metrics", "reports/validation.json", "*/**/.gitignore")


def git_info() -> dict[str, str]:
    """Commit, branch and whether code, config or data pointers differ from that commit.

    Under `dvc exp run` the parameter files are modified on purpose, so git_dirty is true:
    the exact parameters are then in the experiment commit named by the dvc_exp_name tag.
    """
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        return {"git_commit": "no-git", "git_branch": "no-git", "git_dirty": "unknown"}
    excluded = [f":(glob,exclude){p}" for p in PIPELINE_WRITTEN]
    status = _git("status", "--porcelain", "--untracked-files=no", "--", ".", *excluded) or ""
    return {
        "git_commit": sha,
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "git_dirty": str(bool(status)).lower(),
    }


def dvc_file_md5(dvc_file: str | Path) -> str | None:
    """md5 of the first output recorded in a .dvc pointer file."""
    path = Path(dvc_file)
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    outs = data.get("outs") or []
    return outs[0].get("md5") if outs else None


def dvc_lock_out_md5(stage: str, out_path: str, lock_file: str | Path = "dvc.lock") -> str | None:
    """md5 recorded in dvc.lock for one output of one stage (None before the first repro)."""
    path = Path(lock_file)
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for out in (data.get("stages", {}).get(stage) or {}).get("outs", []):
        if out.get("path") == out_path:
            return out.get("md5")
    return None


def lineage_tags(raw_path: str, processed_dir: str | None = None) -> dict[str, str]:
    tags = dict(git_info())
    tags["data_raw_md5"] = dvc_file_md5(f"{raw_path}.dvc") or "untracked"
    if processed_dir:
        tags["data_processed_md5"] = dvc_lock_out_md5("prepare", processed_dir) or "unknown"
    for env, tag in [
        ("DVC_EXP_NAME", "dvc_exp_name"),
        ("DVC_EXP_BASELINE_REV", "dvc_exp_baseline"),
    ]:
        if os.environ.get(env):
            tags[tag] = os.environ[env]
    return tags


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"model": {"C": 2}} -> {"model.C": 2}; lists are kept as strings."""
    flat: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


def server_is_up(uri: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def resolve_tracking_uri(uri: str, fallback: str, timeout: float = 2.0) -> tuple[str, bool]:
    """Return (uri to use, whether the fallback was chosen)."""
    if uri.startswith(("http://", "https://")) and not server_is_up(uri, timeout):
        log.warning("MLflow server %s not reachable: logging to %s instead", uri, fallback)
        return fallback, True
    return uri, False


@contextmanager
def mlflow_run(cfg, run_name: str, tags: dict[str, str]) -> Iterator[Any]:
    """Start an MLflow run on the configured server (or the local fallback)."""
    import mlflow

    uri, fallback = resolve_tracking_uri(
        cfg.mlflow.tracking_uri, cfg.mlflow.fallback_uri, cfg.mlflow.connect_timeout
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    tags = {**tags, "tracking_fallback": str(fallback).lower()}
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


def log_params(params: dict[str, Any]) -> None:
    """Log flattened params, in chunks (MLflow limits a batch to 100 params)."""
    import mlflow

    items = [(k, str(v)[:6000]) for k, v in flatten(params).items()]
    for i in range(0, len(items), 100):
        mlflow.log_params(dict(items[i : i + 100]))
