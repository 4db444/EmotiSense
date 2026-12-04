from pathlib import Path

from matplotlib.pyplot import subplots
from numpy import ndarray
from pandas import DataFrame
from seaborn import barplot, heatmap

from ..config import EMOTION_LABELS
from .save_figure import _save_figure


def plot_confusion_matrices (matrices : dict[str, ndarray], path : Path) -> None:
    """One row-normalised confusion matrix per model."""
    columns = min(3, len(matrices))
    rows = -(-len(matrices) // columns)
    _, axes = subplots(rows, columns, figsize=(6 * columns, 5 * rows), squeeze=False)
    flat = axes.ravel()
    labels = list(EMOTION_LABELS.values())
    for ax, (name, matrix) in zip(flat, matrices.items()):
        heatmap(matrix, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    for ax in flat[len(matrices):]:
        ax.axis("off")
    _save_figure(path, "confusion_matrices.png")


def plot_model_comparison (table : DataFrame, path : Path) -> None:
    """Macro-F1 and the recall of anger and fear for every model."""
    long = table.melt(
        id_vars="model",
        value_vars=["macro_f1", "recall_anger", "recall_fear"],
        var_name="metric",
        value_name="score",
    )
    _, ax = subplots(figsize=(9, 4.5))
    barplot(data=long, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(max(0.0, long["score"].min() - 0.05), 1.0)
    ax.set_title("Test set: Macro-F1 and recall of anger / fear")
    ax.tick_params(axis="x", rotation=20)
    _save_figure(path, "model_comparison.png")
