"""Word clouds: one per class, saved separately and as a single grid image."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from wordcloud import WordCloud  # noqa: E402


def class_wordclouds(
    texts: Sequence[str],
    groups: Sequence[str],
    classes: Sequence[str],
    out_dir: str | Path,
    prefix: str,
    title: str,
    seed: int = 42,
) -> list[Path]:
    """Build a word cloud of the texts of each class; return the written image paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    clouds = {}
    for cls in classes:
        corpus = " ".join(t for t, g in zip(texts, groups, strict=True) if g == cls and t)
        if not corpus.strip():
            continue
        cloud = WordCloud(
            width=800,
            height=420,
            background_color="white",
            max_words=80,
            collocations=False,
            random_state=seed,
        ).generate(corpus)
        clouds[cls] = cloud
        path = out_dir / f"{prefix}_{cls}.png"
        cloud.to_file(str(path))
        paths.append(path)

    if clouds:
        n = len(clouds)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 2.9 * rows))
        axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
        for ax in axes:
            ax.axis("off")
        for ax, (cls, cloud) in zip(axes, clouds.items(), strict=False):
            ax.imshow(cloud.to_array(), interpolation="bilinear")
            ax.set_title(cls, fontsize=13)
        fig.suptitle(title, fontsize=14)
        fig.tight_layout()
        grid = out_dir / f"{prefix}_grid.png"
        fig.savefig(grid, dpi=110)
        plt.close(fig)
        paths.append(grid)
    return paths
