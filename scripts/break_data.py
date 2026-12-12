"""Corrupt the raw data on purpose, to show that the validate stage stops the pipeline.

python scripts/break_data.py            # adds an unknown label, an empty text, a missing label
dvc repro                               # fails at `validate`, nothing is trained

Restore the real data. `dvc repro` has already stored the broken file and rewritten the
pointer (it commits changed data sources before running stages), so take the pointer from Git:

git checkout -- data/raw/bbc-text.csv.dvc reports/validation.json
dvc checkout data/raw/bbc-text.csv.dvc
"""

import argparse
from pathlib import Path

import pandas as pd

BAD_ROWS = [
    {"category": "weather", "text": "heavy snow is expected across scotland this weekend"},
    {"category": "sport", "text": "   "},
    {"category": None, "text": "an article whose label was lost"},
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/bbc-text.csv"))
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    broken = pd.concat([df, pd.DataFrame(BAD_ROWS)], ignore_index=True)
    broken.to_csv(args.data, index=False, lineterminator="\n")
    print(f"Added {len(BAD_ROWS)} invalid rows to {args.data}")


if __name__ == "__main__":
    main()
