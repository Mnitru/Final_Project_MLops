"""Create the second version of the raw data: remove duplicated articles.

    python scripts/make_data_v2.py --data data/raw/bbc-text.csv
    dvc add data/raw/bbc-text.csv

The v1 file contains 99 articles that appear twice (same text, same label). With duplicates, the
same article can land in both the training and the test split, which inflates the test score.
The file is rewritten in place: DVC keeps both versions, Git keeps both pointers (tags data-v1,
data-v2).
"""

import argparse
from pathlib import Path

import pandas as pd


def deduplicate(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Keep the first occurrence of each text."""
    return df.drop_duplicates(subset=[text_col], keep="first").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw/bbc-text.csv"))
    parser.add_argument("--text-col", default="text")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    out = deduplicate(df, args.text_col)
    out.to_csv(args.data, index=False, lineterminator="\n")
    print(
        f"{args.data}: {len(df)} -> {len(out)} rows ({len(df) - len(out)} duplicated texts removed)"
    )


if __name__ == "__main__":
    main()
