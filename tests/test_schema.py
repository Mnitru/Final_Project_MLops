import pandas as pd
import pytest

from bbc.schema import build_schema, validate_dataframe

CLASSES = ["business", "entertainment", "politics", "sport", "tech"]


@pytest.fixture
def schema():
    return build_schema("text", "category", CLASSES)


def frame(rows):
    return pd.DataFrame(rows, columns=["category", "text"])


def test_valid_data_passes(schema):
    report = validate_dataframe(frame([["sport", "a goal"], ["tech", "a phone"]]), schema)
    assert report["status"] == "passed"
    assert report["n_failures"] == 0


def test_unknown_label_fails(schema):
    report = validate_dataframe(frame([["weather", "snow"]]), schema)
    assert report["status"] == "failed"
    assert any(f["column"] == "category" for f in report["failures_by_check"])


def test_blank_text_fails(schema):
    report = validate_dataframe(frame([["sport", "   "]]), schema)
    assert report["status"] == "failed"
    assert any("empty" in str(f["check"]) for f in report["failures_by_check"])


def test_missing_value_fails(schema):
    report = validate_dataframe(frame([[None, "text"], ["sport", None]]), schema)
    assert report["status"] == "failed"
    assert report["n_failures"] >= 2


def test_extra_column_fails(schema):
    df = frame([["sport", "goal"]]).assign(extra=1)
    assert validate_dataframe(df, schema)["status"] == "failed"


def test_real_dataset_passes(schema, root):
    path = root / "data" / "raw" / "bbc-text.csv"
    if not path.exists():
        pytest.skip("raw data not pulled (dvc pull)")
    assert validate_dataframe(pd.read_csv(path), schema)["status"] == "passed"
