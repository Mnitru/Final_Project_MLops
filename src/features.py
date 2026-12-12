"""Stage `features`: TF-IDF features for the classical models, fitted on the training split only.

    python src/features.py features.ngram_max=1
dvc.yaml runs it with hydra.run.dir=data/features.
"""

import logging
from pathlib import Path

import hydra
import joblib
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline

from bbc.utils import write_json

log = logging.getLogger(__name__)


def build_vectorizer(fcfg) -> Pipeline:
    """Word n-gram counts followed by TF-IDF weighting (as in Main_ML.py)."""
    return Pipeline(
        [
            (
                "counts",
                CountVectorizer(
                    ngram_range=(int(fcfg.ngram_min), int(fcfg.ngram_max)),
                    min_df=fcfg.min_df,
                    max_df=fcfg.max_df,
                    max_features=fcfg.max_features,
                ),
            ),
            ("tfidf", TfidfTransformer(norm=fcfg.norm, sublinear_tf=bool(fcfg.sublinear_tf))),
        ]
    )


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    processed = Path(cfg.paths.processed_dir)
    label_col = cfg.data.label_col
    train = pd.read_csv(processed / "train.csv", keep_default_na=False)
    test = pd.read_csv(processed / "test.csv", keep_default_na=False)

    vectorizer = build_vectorizer(cfg.features)
    X_train = vectorizer.fit_transform(train["text_clean"])
    X_test = vectorizer.transform(test["text_clean"])

    joblib.dump(vectorizer, out_dir / "vectorizer.joblib")
    joblib.dump(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": train[label_col].tolist(),
            "y_test": test[label_col].tolist(),
            "doc_id_test": test["doc_id"].tolist(),
            "text_clean_test": test["text_clean"].tolist(),
        },
        out_dir / "tfidf.joblib",
    )
    write_json(
        out_dir / "stats.json",
        {
            "n_features": int(X_train.shape[1]),
            "n_train": X_train.shape[0],
            "n_test": X_test.shape[0],
        },
    )
    log.info(
        "TF-IDF: %d features, train %s, test %s", X_train.shape[1], X_train.shape, X_test.shape
    )


if __name__ == "__main__":
    main()
