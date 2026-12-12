"""Figures of the report that the pipeline does not produce itself.

python report/make_figures.py      (after `dvc pull`; reads both data versions from the DVC cache)

Writes report/figures/*.png, experiments.csv (dvc exp show) and significance.csv (McNemar tests).
"""

from __future__ import annotations

import io
import subprocess
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
# Commits the two experiment rounds of the report were run from (see scripts/run_experiments.sh)
EXPERIMENT_BASELINES = ["3998f24", "2c2c5d9"]

# Categorical slots in fixed order (blue, orange, aqua, yellow), text in neutral inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MODEL_COLORS = {"logreg": BLUE, "naive_bayes": ORANGE, "lstm": AQUA, "bert": YELLOW}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def cached_csv(tag: str) -> pd.DataFrame:
    """Raw data of a Git tag, read from the DVC cache through the md5 of its pointer file."""
    pointer = subprocess.run(
        ["git", "show", f"{tag}:data/raw/bbc-text.csv.dvc"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    md5 = yaml.safe_load(pointer)["outs"][0]["md5"]
    return pd.read_csv(ROOT / ".dvc" / "cache" / "files" / "md5" / md5[:2] / md5[2:])


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


def class_distribution(v1: pd.DataFrame, v2: pd.DataFrame) -> None:
    c1 = v1["category"].value_counts().reindex(CLASSES)
    c2 = v2["category"].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = range(len(CLASSES))
    w = 0.38
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], c1, w, color=BLUE, label=f"v1 ({len(v1)} articles)")
    b2 = ax.bar(
        [i + w / 2 + 0.01 for i in x], c2, w, color=ORANGE, label=f"v2 ({len(v2)} articles)"
    )
    for bars in (b1, b2):
        ax.bar_label(bars, padding=2, fontsize=8, color=TEXT)
    ax.set_xticks(list(x), CLASSES)
    ax.set_ylabel("articles")
    ax.set_title("Articles per class in the two data versions")
    ax.legend(loc="upper right", ncols=2)
    ax.set_ylim(0, max(c1.max(), c2.max()) * 1.18)
    save(fig, "class_distribution.png")


def length_distribution(v2: pd.DataFrame) -> None:
    words = v2["text"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.hist(
        words.clip(upper=1500),
        bins=range(0, 1525, 25),
        color=BLUE,
        edgecolor="white",
        linewidth=0.6,
    )
    top = ax.get_ylim()[1]
    for q, label, height in [(0.5, "median", 0.9), (0.95, "95th percentile", 0.7)]:
        v = words.quantile(q)
        ax.axvline(v, color=TEXT, linewidth=1, linestyle="--")
        ax.text(v + 15, top * height, f"{label}: {v:.0f} words", fontsize=8, color=TEXT)
    ax.text(
        1490,
        top * 0.12,
        f"longest: {words.max()} words\n(last bar = 1500 or more)",
        fontsize=7.5,
        color=MUTED,
        ha="right",
    )
    ax.set_xlim(0, 1525)
    ax.set_xlabel("words per article (data v2)")
    ax.set_ylabel("articles")
    ax.set_title("Article length")
    save(fig, "length_distribution.png")


def experiments_table() -> pd.DataFrame:
    """One row per DVC experiment of the two rounds (+ their baselines), from dvc exp show."""
    revs = [arg for rev in EXPERIMENT_BASELINES for arg in ("--rev", rev)]
    raw = subprocess.run(
        ["dvc", "exp", "show", "--csv", *revs], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout
    df = pd.read_csv(io.StringIO(raw))
    df.columns = [c.replace("\\", "/") for c in df.columns]
    df = df[df["rev"] != "workspace"].copy()
    df["Experiment"] = df["Experiment"].fillna("baseline " + df["rev"].astype(str))
    keep = {"Experiment": "experiment", "rev": "rev"}
    for model in MODEL_COLORS:
        for metric in ["accuracy", "macro_f1", "cv_accuracy", "cv_accuracy_std", "val_accuracy"]:
            col = f"metrics/{model}.json:{metric}"
            if col not in df and model == "lstm" and metric == "val_accuracy" and metric in df:
                col = metric  # dvc exp show drops the file prefix of metric names that are unique
            if col in df:
                keep[col] = f"{model}_{metric}"
    params = {
        "conf/model/logreg.yaml:C": "C",
        "conf/model/naive_bayes.yaml:alpha": "alpha",
        "conf/model/lstm.yaml:hidden_size": "hidden_size",
        "conf/model/lstm.yaml:max_len": "max_len",
        "conf/preprocess/default.yaml:normalizer": "normalizer",
        "conf/features/tfidf.yaml:ngram_max": "ngram_max",
    }
    for full, short in params.items():
        # dvc exp show drops the file prefix of a parameter whose name is unique
        col = full if full in df else short if short in df else None
        if col:
            keep[col] = short
    out = df[list(keep)].rename(columns=keep)
    out.to_csv(OUT / "experiments.csv", index=False, lineterminator="\n")
    print("wrote", OUT / "experiments.csv")
    return out


def hyperparameter_curves(exps: pd.DataFrame) -> None:
    """Selection score (CV on the training split) and test accuracy against C and alpha."""
    base = exps[exps["experiment"] == f"baseline {EXPERIMENT_BASELINES[0]}"].iloc[0]
    # (model, parameter, title, experiment prefix, direction of stronger regularisation)
    panels = [
        ("logreg", "C", "Logistic Regression: C (inverse regularisation)", "logreg-", "low"),
        ("naive_bayes", "alpha", "Multinomial Naive Bayes: alpha (smoothing)", "nb-", "high"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, (model, param, title, prefix, stronger) in zip(axes, panels, strict=True):
        rows = exps[exps["experiment"].str.startswith(prefix)]
        rows = pd.concat([rows, base.to_frame().T]).astype({param: float}).sort_values(param)
        x = rows[param].astype(float)
        cv = rows[f"{model}_cv_accuracy"].astype(float)
        sd = rows[f"{model}_cv_accuracy_std"].astype(float)
        test = rows[f"{model}_accuracy"].astype(float)
        ax.fill_between(x, cv - sd, cv + sd, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(
            x,
            cv,
            color=BLUE,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            label="5-fold CV accuracy (train split)",
        )
        ax.plot(
            x,
            test,
            color=ORANGE,
            linewidth=2,
            marker="s",
            markersize=6,
            markeredgecolor="white",
            label="test accuracy",
        )
        # One-standard-error rule: the most regularised value whose CV score is within one
        # standard error (std / sqrt(5 folds)) of the best score
        top = cv.idxmax()
        threshold = cv[top] - sd[top] / 5**0.5
        ok = rows[cv >= threshold]
        best = ok.loc[
            ok[param].astype(float).idxmin()
            if stronger == "low"
            else ok[param].astype(float).idxmax()
        ]
        bx, by = float(best[param]), float(best[f"{model}_cv_accuracy"])
        ax.scatter([bx], [by], s=150, facecolors="none", edgecolors=TEXT, linewidths=1.4, zorder=5)
        ax.annotate(
            f"chosen: {param}={best[param]:g}",
            (bx, by),
            textcoords="offset points",
            xytext=(0, -22),
            ha="center",
            fontsize=8,
            color=TEXT,
        )
        ax.axvline(float(base[param]), color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(
            float(base[param]), ax.get_ylim()[0], " initial", fontsize=7.5, color=MUTED, va="bottom"
        )
        ax.set_xscale("log")
        ax.set_xlabel(param)
        ax.set_ylabel("accuracy")
        ax.set_title(title, fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8)
    save(fig, "hyperparameters.png")


# Test accuracies of the reference table of the project instructions (data v1, other split)
REFERENCE = {"logreg": 0.9658, "naive_bayes": 0.9497, "lstm": 0.9922, "bert": 0.9960}
MODEL_LABELS = {
    "logreg": "TF-IDF + Logistic Regression",
    "naive_bayes": "TF-IDF + Naive Bayes",
    "lstm": "BiLSTM",
    "bert": "DistilBERT",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a proportion k/n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test; b, c = articles that only one of the two models gets wrong."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def predictions() -> pd.DataFrame:
    """One row per test article: actual class and each model's prediction (pipeline outputs)."""
    frames = {m: pd.read_csv(ROOT / "plots" / m / "predictions.csv") for m in MODEL_LABELS}
    df = frames["bert"][["doc_id", "actual"]].copy()
    for m, f in frames.items():
        assert (f["doc_id"].values == df["doc_id"].values).all(), m
        df[m] = f["predicted"].values
    return df


def accuracy_intervals(preds: pd.DataFrame) -> None:
    n = len(preds)
    order = sorted(MODEL_LABELS, key=lambda m: (preds[m] == preds["actual"]).mean())
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for y, m in enumerate(order):
        k = int((preds[m] == preds["actual"]).sum())
        lo, hi = wilson(k, n)
        ax.plot([lo, hi], [y, y], color=MODEL_COLORS[m], linewidth=2, solid_capstyle="round")
        ax.scatter(
            [k / n], [y], s=60, color=MODEL_COLORS[m], edgecolor="white", linewidth=1.5, zorder=3
        )
        # values in a column right of the plot, clear of the intervals and reference markers
        ax.text(
            1.004,
            y,
            f"{k / n:.1%}  ({n - k} errors)",
            va="center",
            fontsize=8.5,
            color=TEXT,
            clip_on=False,
        )
        ax.scatter(
            [REFERENCE[m]],
            [y],
            s=55,
            marker="D",
            facecolor="white",
            edgecolor=MODEL_COLORS[m],
            linewidth=1.5,
            zorder=3,
        )
    ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in order])
    ax.set_xlim(0.925, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel(f"test accuracy on data v2 ({n} articles)")
    ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D(
            [], [], color=MUTED, marker="o", linewidth=2, label="this project, with 95% interval"
        ),
        plt.Line2D(
            [],
            [],
            color=MUTED,
            marker="D",
            markerfacecolor="white",
            linewidth=0,
            label="reference table (data v1, leaky evaluation for the LSTM)",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.3),
        ncol=2,
        fontsize=7.5,
        frameon=False,
    )
    ax.set_title("Test accuracy of the four models")
    save(fig, "accuracy_intervals.png")


def significance(preds: pd.DataFrame) -> None:
    """Pairwise exact McNemar tests on the shared test split."""
    rows = []
    models = list(MODEL_LABELS)
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            wa, wb = preds[a] != preds["actual"], preds[b] != preds["actual"]
            only_a, only_b = int((wa & ~wb).sum()), int((~wa & wb).sum())
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "errors_a": int(wa.sum()),
                    "errors_b": int(wb.sum()),
                    "only_a_wrong": only_a,
                    "only_b_wrong": only_b,
                    "both_wrong": int((wa & wb).sum()),
                    "p_value": round(mcnemar_exact(only_a, only_b), 4),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "significance.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v1, v2 = cached_csv("data-v1"), cached_csv("data-v2")
    class_distribution(v1, v2)
    length_distribution(v2)
    hyperparameter_curves(experiments_table())
    preds = predictions()
    accuracy_intervals(preds)
    significance(preds)


if __name__ == "__main__":
    main()
