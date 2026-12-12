"""Stage `evaluate`: compare the trained models, analyse their errors, draw the word clouds.

dvc.yaml runs it with hydra.run.dir=reports/evaluate. Outputs:
    metrics/summary.json            accuracy and macro F1 of every model, best model
    reports/evaluate/*.png          comparison charts, confusion matrices, word clouds per class
    reports/evaluate/errors.csv     test articles misclassified by the best model
"""

import logging
from pathlib import Path

import hydra
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix

from bbc.plots import class_wordclouds
from bbc.tracking import lineage_tags, log_params, mlflow_run
from bbc.utils import read_json, to_dict, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)


def comparison_chart(table: pd.DataFrame, path: Path) -> None:
    ax = table[["accuracy", "macro_f1"]].plot.bar(figsize=(7, 4), rot=0, width=0.7)
    low = max(0.0, float(table[["accuracy", "macro_f1"]].min().min()) - 0.03)
    ax.set_ylim(low, 1.0)
    ax.set_title("Test accuracy and macro F1 by model")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=120)
    plt.close(ax.figure)


def per_class_heatmap(table: pd.DataFrame, classes: list[str], path: Path) -> None:
    data = table[[f"f1_{c}" for c in classes]].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(table) + 1.6))
    im = ax.imshow(data, cmap="Greens", vmin=max(0.0, data.min() - 0.02), vmax=1.0)
    ax.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
    ax.set_yticks(range(len(table)), table.index)
    for i, j in np.ndindex(data.shape):
        ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title("F1 score per class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def confusion_grid(preds: dict[str, pd.DataFrame], classes: list[str], path: Path) -> None:
    n = len(preds)
    ncols = 2 if n == 4 else n  # 2 x 2 for four models, one row otherwise
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, (name, df) in zip(axes[:n], preds.items(), strict=True):
        cm = confusion_matrix(df["actual"], df["predicted"], labels=classes)
        off = cm.copy()
        np.fill_diagonal(off, 0)
        ax.imshow(off, cmap="Reds", vmin=0, vmax=max(1, off.max()))
        ax.set_xticks(range(len(classes)), [c[:5] for c in classes], rotation=45)
        ax.set_yticks(range(len(classes)), [c[:5] for c in classes])
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
        ax.set_title(f"{name} ({int(off.sum())} errors)")
        ax.set_xlabel("predicted")
    for ax in axes[::ncols]:
        ax.set_ylabel("actual")
    fig.suptitle("Confusion matrices (errors in red)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    classes = list(cfg.data.classes)
    models = list(cfg.evaluate.models)
    label, text = cfg.data.label_col, cfg.data.text_col

    metrics = {m: read_json(Path(cfg.paths.metrics_dir) / f"{m}.json") for m in models}
    preds = {
        m: pd.read_csv(Path(cfg.paths.plots_dir) / m / "predictions.csv", keep_default_na=False)
        for m in models
    }
    table = pd.DataFrame(metrics).T.loc[models]
    best = str(table["accuracy"].astype(float).idxmax())

    summary = {
        "best_model": best,
        "best_accuracy": float(table.loc[best, "accuracy"]),
        "best_macro_f1": float(table.loc[best, "macro_f1"]),
        "models": {
            m: {
                "accuracy": float(table.loc[m, "accuracy"]),
                "macro_f1": float(table.loc[m, "macro_f1"]),
            }
            for m in models
        },
    }
    write_json(Path(cfg.paths.metrics_dir) / "summary.json", summary)

    comparison_chart(table, out_dir / "model_comparison.png")
    per_class_heatmap(table, classes, out_dir / "f1_per_class.png")
    confusion_grid(preds, classes, out_dir / "confusion_matrices.png")

    # Word clouds of the training articles of each class (what the models learn from)
    processed = Path(cfg.paths.processed_dir)
    train = pd.read_csv(processed / "train.csv", keep_default_na=False)
    test = pd.read_csv(processed / "test.csv", keep_default_na=False).set_index("doc_id")
    class_wordclouds(
        train["text_clean"].tolist(),
        train[label].tolist(),
        classes,
        out_dir / "wordclouds",
        prefix="train",
        title="Training articles by class (cleaned text)",
        seed=int(cfg.seed),
    )

    # Error analysis: articles the best model gets wrong, with what the other models predicted
    merged = preds[best].rename(columns={"predicted": best}).set_index("doc_id")
    for m in models:
        if m != best:
            merged[m] = preds[m].set_index("doc_id")["predicted"]
    errors = merged[merged["actual"] != merged[best]].copy()
    wrong_flags = merged.loc[errors.index, models].ne(errors["actual"], axis=0)
    errors["n_models_wrong"] = wrong_flags.sum(axis=1)
    errors["text_start"] = test.loc[errors.index, text].str.slice(0, 220)
    errors.sort_values("n_models_wrong", ascending=False).head(
        int(cfg.evaluate.n_error_examples)
    ).to_csv(out_dir / "errors.csv", lineterminator="\n")
    wrong = {m: set(merged.index[merged[m] != merged["actual"]]) for m in models}
    pairs = (
        pd.concat(
            [
                p.loc[p["actual"] != p["predicted"], ["actual", "predicted"]].assign(model=m)
                for m, p in preds.items()
            ]
        )
        .value_counts()
        .reset_index(name="count")
    )
    analysis = {
        "n_test": int(len(merged)),
        "errors_per_model": {m: len(w) for m, w in wrong.items()},
        "errors_shared_by_all_models": len(set.intersection(*wrong.values())) if wrong else 0,
        "errors_of_best_model": len(wrong[best]),
        "most_frequent_confusions": pairs.head(12).to_dict("records"),
    }
    write_json(out_dir / "error_analysis.json", analysis)

    tags = lineage_tags(cfg.paths.raw, cfg.paths.processed_dir)
    tags.update(stage="evaluate", preprocess=cfg.preprocess.normalizer, best_model=best)
    with mlflow_run(cfg, run_name="evaluate", tags=tags):
        log_params({"evaluate": to_dict(cfg)["evaluate"], "preprocess": to_dict(cfg)["preprocess"]})
        mlflow.log_metrics(
            {"best_accuracy": summary["best_accuracy"], "best_macro_f1": summary["best_macro_f1"]}
            | {f"accuracy_{m}": v["accuracy"] for m, v in summary["models"].items()}
            | {f"macro_f1_{m}": v["macro_f1"] for m, v in summary["models"].items()}
        )
        mlflow.log_artifacts(str(out_dir), "evaluate")
    log.info("Best model: %s (accuracy %.4f)", best, summary["best_accuracy"])


if __name__ == "__main__":
    main()
