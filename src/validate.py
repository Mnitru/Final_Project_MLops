"""Stage `validate`: refuse the raw dataset if it breaks the Pandera schema.

    python src/validate.py
    python src/validate.py paths.raw=some/other.csv

Writes reports/validation.json (passed or the list of failures) and exits with code 1 on failure,
which stops `dvc repro` before any training.
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from bbc.schema import build_schema, validate_dataframe
from bbc.utils import write_json

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    df = pd.read_csv(cfg.paths.raw)
    schema = build_schema(cfg.data.text_col, cfg.data.label_col, cfg.data.classes)
    report = validate_dataframe(df, schema)
    report["path"] = cfg.paths.raw
    out = write_json(Path(cfg.paths.reports_dir) / "validation.json", report)

    if report["status"] != "passed":
        for row in report["failures_by_check"]:
            log.error("%s | %s | %s failure(s)", row["column"], row["check"], row["n_failures"])
        log.error("Validation FAILED: %s rule violation(s), see %s", report["n_failures"], out)
        raise SystemExit(1)
    log.info("Validation passed: %d rows, report in %s", report["n_rows"], out)


if __name__ == "__main__":
    main()
