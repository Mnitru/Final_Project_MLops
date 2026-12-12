"""Stage `quality_gate`: fail the pipeline if the best test accuracy is under the threshold.

The threshold (conf/config.yaml, quality_gate.min_accuracy) is justified there.
"""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from bbc.utils import read_json, write_json

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    summary = read_json(Path(cfg.paths.metrics_dir) / "summary.json")
    threshold = float(cfg.quality_gate.min_accuracy)
    passed = summary["best_accuracy"] >= threshold
    result = {
        "passed": passed,
        "best_model": summary["best_model"],
        "best_accuracy": summary["best_accuracy"],
        "min_accuracy": threshold,
    }
    write_json(Path(cfg.paths.metrics_dir) / "quality_gate.json", result)
    if not passed:
        log.error(
            "Quality gate FAILED: best accuracy %.4f < %.4f", summary["best_accuracy"], threshold
        )
        raise SystemExit(1)
    log.info(
        "Quality gate passed: %s %.4f >= %.4f",
        summary["best_model"],
        summary["best_accuracy"],
        threshold,
    )


if __name__ == "__main__":
    main()
