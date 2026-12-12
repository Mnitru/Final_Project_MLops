from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["business", "entertainment", "politics", "sport", "tech"]


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def nltk_ready():
    from bbc.text import ensure_nltk

    ensure_nltk(ROOT / ".nltk_data")
    return True
