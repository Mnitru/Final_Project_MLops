"""Trace an MLflow run back to the code, parameters and data that produced it.

    python scripts/trace_run.py <run_id> [--tracking-uri http://127.0.0.1:5000]

Reads the lineage tags of the run and checks them against the current checkout:
    code        git_commit of the run vs HEAD (src/, conf/, dvc.yaml, requirements)
    parameters  parameters logged with the run vs the resolved Hydra config of models/<model>
    raw data    data_raw_md5 vs the pointer data/raw/bbc-text.csv.dvc and the file on disk
    split       data_processed_md5 vs the output of `prepare` in dvc.lock
    outputs     the run id written in models/<model>/run_info.json
and prints the commands that bring back the state of the run when something differs.
Self-contained (no import from src/) so that it also works after checking out an old commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bbc-text.csv"
CODE_PATHS = ["src", "conf", "dvc.yaml", "requirements.txt"]


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def file_md5(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pointer_md5(dvc_file: Path) -> str | None:
    if not dvc_file.exists():
        return None
    outs = (yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}).get("outs") or []
    return outs[0].get("md5") if outs else None


def lock_md5(stage: str, out_path: str) -> str | None:
    lock = ROOT / "dvc.lock"
    if not lock.exists():
        return None
    stages = (yaml.safe_load(lock.read_text(encoding="utf-8")) or {}).get("stages", {})
    for out in (stages.get(stage) or {}).get("outs", []):
        if out.get("path") == out_path:
            return out.get("md5")
    return None


def dir_diff(md5_a: str, md5_b: str | None) -> list[str] | None:
    """Files that differ between two DVC directory outputs, from their manifests in the cache."""
    manifests = []
    for md5 in (md5_a, md5_b):
        path = ROOT / ".dvc" / "cache" / "files" / "md5" / str(md5)[:2] / str(md5)[2:]
        if not md5 or not path.exists():
            return None
        manifests.append({e["relpath"]: e["md5"] for e in json.loads(path.read_text())})
    a, b = manifests
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, f"{key}."))
        else:
            flat[key] = str(v)
    return flat


def line(ok: bool | None, label: str, detail: str) -> bool | None:
    mark = {True: "OK  ", False: "DIFF", None: "--  "}[ok]
    print(f"  [{mark}] {label:<11} {detail}")
    return ok


def short(value: str | None) -> str:
    return (value or "missing")[:12]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_id")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = ap.parse_args()

    run = MlflowClient(args.tracking_uri).get_run(args.run_id)
    tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
    model = tags.get("model")
    commit = tags.get("git_commit", "")
    exp_name = tags.get("dvc_exp_name")
    print(f"Run {run.info.run_id} ({run.info.run_name})")
    acc = metrics.get("accuracy")
    print(f"  test accuracy {acc:.4f}" if acc is not None else "  no accuracy metric")
    print(
        f"  commit {commit[:7]}  branch {tags.get('git_branch')}  dirty {tags.get('git_dirty')}"
        + (f"  DVC experiment {exp_name}" if exp_name else "")
    )
    print(f"\nCurrent checkout: {git('log', '--oneline', '-1').stdout.strip()}")

    results: list[bool | None] = []
    # Code: the commit of the run and HEAD may differ only by results (dvc.lock, metrics)
    changed = git("diff", "--name-only", commit, "HEAD", "--", *CODE_PATHS).stdout.split()
    results.append(
        line(
            not changed,
            "code",
            f"src/, conf/, dvc.yaml identical to {commit[:7]}"
            if not changed
            else f"{len(changed)} file(s) changed since {commit[:7]}: " + ", ".join(changed[:4]),
        )
    )

    # Parameters: the resolved Hydra configuration saved with the stage output
    hydra_cfg = ROOT / "models" / str(model) / ".hydra" / "config.yaml"
    if model and hydra_cfg.exists():
        current = flatten(yaml.safe_load(hydra_cfg.read_text(encoding="utf-8")))
        common = [k for k in params if k in current]
        differ = [k for k in common if params[k] != current[k]]
        detail = (
            f"{len(common)} logged parameters equal to models/{model}/.hydra/config.yaml"
            if not differ
            else "differ: " + ", ".join(f"{k}={params[k]} (now {current[k]})" for k in differ[:4])
        )
        results.append(line(not differ, "parameters", detail))
    else:
        results.append(line(None, "parameters", "no stage output to compare with"))

    # Raw data: the tag, the pointer in Git and the bytes on disk
    tag_raw, ptr_raw, disk_raw = (
        tags.get("data_raw_md5"),
        pointer_md5(RAW.with_suffix(".csv.dvc")),
        file_md5(RAW),
    )
    results.append(
        line(
            tag_raw == ptr_raw == disk_raw,
            "raw data",
            f"run {short(tag_raw)}  pointer {short(ptr_raw)}  file {short(disk_raw)}",
        )
    )

    # Prepared split: the md5 of the prepare output in dvc.lock
    tag_proc, lock_proc = tags.get("data_processed_md5"), lock_md5("prepare", "data/processed")
    if tag_proc:
        detail = f"run {short(tag_proc)}  dvc.lock {short(lock_proc)}"
        if tag_proc != lock_proc and (diff := dir_diff(tag_proc, lock_proc)) is not None:
            detail += "; files that differ: " + (", ".join(diff) or "none")
        results.append(line(tag_proc == lock_proc, "split", detail))

    # Outputs: which run produced the model folder now on disk
    info = ROOT / "models" / str(model) / "run_info.json"
    if model and info.exists():
        produced_by = json.loads(info.read_text())["mlflow_run_id"]
        results.append(
            line(
                produced_by == run.info.run_id,
                "outputs",
                f"models/{model} was produced by run {produced_by[:12]}",
            )
        )

    print()
    if all(r is not False for r in results):
        print("The checkout matches the run: its code, parameters and data are on disk.")
        return
    print("To bring back the state of this run:")
    if exp_name and tags.get("git_dirty") == "true":
        print(f"  dvc exp apply {exp_name}      # the experiment: baseline + its parameters")
        baseline = tags.get("dvc_exp_baseline", commit)[:7]
        print(f"  (if the experiment was removed: git checkout {baseline}")
        print("   and set the parameters logged in the run with dvc exp run -S ...)")
    else:
        print(f"  git checkout {commit[:7]}      # code, parameters and data pointers")
    print("  dvc checkout              # data and outputs from the cache (dvc pull if missing)")
    print("  dvc repro                 # reruns only what the cache does not hold")


if __name__ == "__main__":
    main()
