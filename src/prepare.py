"""Stage `prepare`: clean and normalize the articles, then split them into train and test.

    python src/prepare.py                                   # writes to outputs/<date>/<time>/
    python src/prepare.py preprocess.normalizer=stem        # another preprocessing choice
dvc.yaml runs it with hydra.run.dir=data/processed, so the resolved configuration
(.hydra/config.yaml) is stored next to the data it produced.
"""

import logging
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from bbc.text import TextCleaner, ensure_nltk
from bbc.utils import write_json

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    text_col, label_col = cfg.data.text_col, cfg.data.label_col

    ensure_nltk(cfg.paths.nltk_data)
    cleaner = TextCleaner.from_config(cfg.preprocess)

    df = pd.read_csv(cfg.paths.raw)
    df.insert(0, "doc_id", range(len(df)))  # row number in the raw file, to trace errors back
    df["text_clean"] = df[text_col].map(cleaner)

    train, test = train_test_split(
        df,
        test_size=float(cfg.data.test_size),
        random_state=int(cfg.seed),
        stratify=df[label_col] if cfg.data.stratify else None,
    )
    columns = ["doc_id", label_col, text_col, "text_clean"]
    # "\n" line endings: identical bytes (and DVC hashes) on Windows, Linux and macOS
    train[columns].to_csv(out_dir / "train.csv", index=False, lineterminator="\n")
    test[columns].to_csv(out_dir / "test.csv", index=False, lineterminator="\n")

    n_tokens = df["text_clean"].str.split().str.len()
    stats = {
        "n_rows": int(len(df)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_duplicated_texts": int(df[text_col].duplicated().sum()),
        "normalizer": cfg.preprocess.normalizer,
        "tokens_per_doc_mean": round(float(n_tokens.mean()), 2),
        "tokens_per_doc_median": float(n_tokens.median()),
        "vocabulary_size": int(len({w for t in df["text_clean"] for w in t.split()})),
        "train_class_counts": train[label_col].value_counts().sort_index().to_dict(),
        "test_class_counts": test[label_col].value_counts().sort_index().to_dict(),
    }
    write_json(out_dir / "stats.json", stats)
    log.info("Prepared %d train / %d test rows in %s", len(train), len(test), out_dir)


if __name__ == "__main__":
    main()
