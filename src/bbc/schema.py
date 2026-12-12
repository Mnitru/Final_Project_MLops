"""Pandera schema of the raw dataset, and a readable failure report."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors


def build_schema(text_col: str, label_col: str, classes: Sequence[str]) -> pa.DataFrameSchema:
    """Exactly two columns; a label among the known classes; a text that is not empty."""
    return pa.DataFrameSchema(
        {
            label_col: pa.Column(
                str,
                checks=pa.Check.isin(list(classes), error=f"label must be one of {list(classes)}"),
                nullable=False,
            ),
            text_col: pa.Column(
                str,
                checks=pa.Check(
                    lambda s: s.str.strip().str.len() > 0, error="text must not be empty"
                ),
                nullable=False,
            ),
        },
        strict=True,
        name="bbc_raw",
    )


def validate_dataframe(df: pd.DataFrame, schema: pa.DataFrameSchema) -> dict[str, Any]:
    """Validate every rule (lazy mode) and return a JSON-serialisable report."""
    report: dict[str, Any] = {
        "schema": schema.name,
        "n_rows": int(len(df)),
        "columns": list(map(str, df.columns)),
    }
    try:
        schema.validate(df, lazy=True)
    except SchemaErrors as err:
        cases = err.failure_cases.copy()
        cases["failure_case"] = cases["failure_case"].astype(str).str.slice(0, 120)
        cases = cases.astype(object).where(cases.notna(), None)
        by_check = (
            cases.groupby(["column", "check"], dropna=False).size().reset_index(name="n_failures")
        )
        report.update(
            status="failed",
            n_failures=int(len(cases)),
            failures_by_check=by_check.astype(object)
            .where(by_check.notna(), None)
            .to_dict("records"),
            failure_cases=cases[["column", "check", "index", "failure_case"]]
            .head(200)
            .to_dict("records"),
        )
        return report
    report.update(status="passed", n_failures=0)
    return report
