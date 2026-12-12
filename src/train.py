"""Stage `train`: train one model, evaluate it on the test split and log the run to MLflow.

    python src/train.py model=logreg model.C=2
    python src/train.py -m model=logreg model.C=0.5,2,8          # Hydra sweep, one run per value
    python src/train.py model=lstm model.hidden_size=64

dvc.yaml runs `python src/train.py model=<name> pipeline=true hydra.run.dir=models/<name>`:
the model and its resolved config go to models/<name>, the metrics to metrics/<name>.json and
the plots to plots/<name>. Ad-hoc runs keep everything in their own Hydra output folder.
"""

import logging
import time
from pathlib import Path

import hydra
import joblib
import matplotlib
import mlflow
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate

from bbc.metrics import classification_metrics, plot_confusion, report_text
from bbc.models import build_classifier
from bbc.plots import class_wordclouds
from bbc.tracking import flatten, lineage_tags, log_params, mlflow_run
from bbc.utils import set_seed, to_dict, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)

# MLflow 3 saves scikit-learn models with skops, which only loads allow-listed types.
SKOPS_TRUSTED_TYPES = ["numpy.dtype"]


def fit_sklearn(cfg: DictConfig, out_dir: Path) -> dict:
    data = joblib.load(Path(cfg.paths.features_dir) / "tfidf.joblib")
    clf = build_classifier(cfg.model, int(cfg.seed))
    start = time.perf_counter()
    clf.fit(data["X_train"], data["y_train"])
    seconds = time.perf_counter() - start
    joblib.dump(clf, out_dir / "model.joblib")

    # Model selection score: k-fold CV on the training split only (the test split stays unseen).
    # The TF-IDF vocabulary/idf come from the whole training split: a small optimism, the same
    # for every candidate, so the ranking of hyperparameters is not affected.
    folds = StratifiedKFold(
        int(cfg.model_selection.cv_folds), shuffle=True, random_state=int(cfg.seed)
    )
    cv = cross_validate(
        clone(clf), data["X_train"], data["y_train"], cv=folds, scoring=["accuracy", "f1_macro"]
    )

    def log_model() -> None:
        mlflow.sklearn.log_model(
            clf, name="model", serialization_format="skops", skops_trusted_types=SKOPS_TRUSTED_TYPES
        )
        mlflow.log_artifact(str(Path(cfg.paths.features_dir) / "vectorizer.joblib"), "model_inputs")

    return {
        "y_test": data["y_test"],
        "y_pred": clf.predict(data["X_test"]).tolist(),
        "doc_id": data["doc_id_test"],
        "texts": data["text_clean_test"],
        "extra": {
            "train_seconds": round(seconds, 3),
            "n_features": int(data["X_train"].shape[1]),
            "cv_accuracy": round(float(cv["test_accuracy"].mean()), 6),
            "cv_accuracy_std": round(float(cv["test_accuracy"].std()), 6),
            "cv_macro_f1": round(float(cv["test_f1_macro"].mean()), 6),
        },
        "log_model": log_model,
    }


def _history_outputs(history: list[dict], out_dir: Path, plots_dir: Path, title: str) -> None:
    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / "history.csv", index=False, lineterminator="\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric in zip(axes, ["loss", "acc"], strict=True):
        for split in ["train", "val"]:
            col = f"{split}_{metric}"
            if col in hist:
                ax.plot(hist["epoch"], hist[col], marker="o", label=split)
        ax.set_xlabel("epoch")
        ax.set_title(f"{title}: {metric}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "training_curve.png", dpi=110)
    plt.close(fig)


def _read_split(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    processed = Path(cfg.paths.processed_dir)
    return (
        pd.read_csv(processed / "train.csv", keep_default_na=False),
        pd.read_csv(processed / "test.csv", keep_default_na=False),
    )


def fit_lstm(cfg: DictConfig, out_dir: Path, plots_dir: Path) -> dict:
    import torch

    from bbc.lstm import train_lstm

    train, test = _read_split(cfg)
    label = cfg.data.label_col
    result = train_lstm(
        train["text_clean"].tolist(),
        train[label].tolist(),
        test["text_clean"].tolist(),
        cfg.data.classes,
        cfg.model,
        int(cfg.seed),
        on_epoch=lambda row: mlflow.log_metrics(
            {f"epoch_{k}": v for k, v in row.items() if k != "epoch"}, step=int(row["epoch"])
        ),
    )
    torch.save(result.model.state_dict(), out_dir / "model.pt")
    write_json(out_dir / "vocab.json", result.vocab.to_dict())
    _history_outputs(result.history, out_dir, plots_dir, "LSTM")

    def log_model() -> None:
        for name in ["model.pt", "vocab.json", "history.csv"]:
            mlflow.log_artifact(str(out_dir / name), "model")

    return {
        "y_test": test[label].tolist(),
        "y_pred": result.test_pred,
        "doc_id": test["doc_id"].tolist(),
        "texts": test["text_clean"].tolist(),
        "extra": {
            "train_seconds": round(result.train_seconds, 3),
            "best_epoch": result.best_epoch,
            "epochs_run": len(result.history),
            "val_accuracy": round(float(result.history[result.best_epoch - 1]["val_acc"]), 6),
            "val_loss": round(float(result.history[result.best_epoch - 1]["val_loss"]), 6),
            "vocab_size_used": len(result.vocab),
        },
        "tags": {"device": result.device},
        "log_model": log_model,
    }


def fit_bert(cfg: DictConfig, out_dir: Path, plots_dir: Path) -> dict:
    from bbc.bert import train_bert

    train, test = _read_split(cfg)
    label, text = cfg.data.label_col, cfg.data.text_col
    result = train_bert(
        train[text].tolist(),
        train[label].tolist(),
        test[text].tolist(),
        cfg.data.classes,
        cfg.model,
        int(cfg.seed),
        on_epoch=lambda row: mlflow.log_metrics(
            {f"epoch_{k}": v for k, v in row.items() if k != "epoch"}, step=int(row["epoch"])
        ),
    )
    # The weights (~250 MB) stay out of Git and of the DVC remote: see README.
    weights_dir = Path(cfg.paths.large_artifacts_dir) / cfg.model.name
    result.model.save_pretrained(weights_dir)
    result.tokenizer.save_pretrained(weights_dir)
    _history_outputs(result.history, out_dir, plots_dir, "BERT")

    def log_model() -> None:
        mlflow.log_artifacts(str(weights_dir), "model")

    return {
        "y_test": test[label].tolist(),
        "y_pred": result.test_pred,
        "doc_id": test["doc_id"].tolist(),
        "texts": test["text_clean"].tolist(),
        "extra": {"train_seconds": round(result.train_seconds, 3)},
        "tags": {"device": result.device, "pretrained_revision": result.model_revision},
        "log_model": log_model,
    }


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    name = cfg.model.name
    if cfg.pipeline:
        metrics_path = Path(cfg.paths.metrics_dir) / f"{name}.json"
        plots_dir = Path(cfg.paths.plots_dir) / name
    else:
        metrics_path = out_dir / "metrics.json"
        plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    classes = list(cfg.data.classes)
    set_seed(int(cfg.seed))

    tags = lineage_tags(cfg.paths.raw, cfg.paths.processed_dir)
    tags.update(
        stage="train",
        model=name,
        model_family=cfg.model.family,
        preprocess=cfg.preprocess.normalizer,
        pipeline_run=str(bool(cfg.pipeline)).lower(),
    )
    with mlflow_run(cfg, run_name=name, tags=tags) as run:
        log_params(to_dict(cfg))
        if cfg.model.family == "sklearn":
            res = fit_sklearn(cfg, out_dir)
        elif cfg.model.family == "lstm":
            res = fit_lstm(cfg, out_dir, plots_dir)
        elif cfg.model.family == "bert":
            res = fit_bert(cfg, out_dir, plots_dir)
        else:
            raise ValueError(f"Unknown model family '{cfg.model.family}'")

        metrics = classification_metrics(res["y_test"], res["y_pred"], classes)
        metrics.update(res["extra"])
        write_json(metrics_path, metrics)

        pd.DataFrame(
            {"doc_id": res["doc_id"], "actual": res["y_test"], "predicted": res["y_pred"]}
        ).to_csv(plots_dir / "predictions.csv", index=False, lineterminator="\n")
        plot_confusion(
            res["y_test"],
            res["y_pred"],
            classes,
            plots_dir / "confusion_matrix.png",
            title=f"{name}: accuracy {metrics['accuracy']:.4f}",
        )
        class_wordclouds(
            res["texts"],
            res["y_pred"],
            classes,
            plots_dir / "wordclouds",
            prefix="predicted",
            title=f"{name}: test articles grouped by predicted class",
            seed=int(cfg.seed),
        )
        (out_dir / "classification_report.txt").write_text(  # LF on every OS
            report_text(res["y_test"], res["y_pred"], classes), encoding="utf-8", newline="\n"
        )

        mlflow.set_tags(res.get("tags", {}))
        mlflow.log_metrics({k: float(v) for k, v in flatten(metrics).items()})
        mlflow.log_artifacts(str(plots_dir), "plots")
        mlflow.log_artifact(str(out_dir / "classification_report.txt"))
        hydra_dir = out_dir / ".hydra"
        if hydra_dir.exists():
            mlflow.log_artifacts(str(hydra_dir), "hydra_config")
        res["log_model"]()

        write_json(
            out_dir / "run_info.json",
            {
                "mlflow_run_id": run.info.run_id,
                "mlflow_experiment_id": run.info.experiment_id,
                "tracking_uri": mlflow.get_tracking_uri(),
            },
        )
    log.info("%s: accuracy=%.4f macro_f1=%.4f", name, metrics["accuracy"], metrics["macro_f1"])


if __name__ == "__main__":
    main()
