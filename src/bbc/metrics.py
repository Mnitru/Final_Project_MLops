"""Classification metrics and confusion-matrix plots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]
) -> dict[str, float]:
    """Accuracy, macro / weighted F1, macro precision and recall, and the F1 of each class."""
    classes = list(classes)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=classes, average="weighted", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        ),
    }
    per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    metrics.update({f"f1_{c}": v for c, v in zip(classes, per_class, strict=True)})
    return {k: float(round(v, 6)) for k, v in metrics.items()}


def report_text(y_true, y_pred, classes) -> str:
    return classification_report(y_true, y_pred, labels=list(classes), digits=4, zero_division=0)


def plot_confusion(y_true, y_pred, classes: Sequence[str], path: str | Path, title: str) -> Path:
    """Confusion matrix with counts, rows = actual, columns = predicted."""
    classes = list(classes)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    threshold = cm.max() / 2 if cm.max() else 0
    for i, j in np.ndindex(cm.shape):
        ax.text(
            j,
            i,
            int(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black",
            fontsize=10,
        )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
