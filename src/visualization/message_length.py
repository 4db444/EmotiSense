from pathlib import Path

from matplotlib.pyplot import figure, title, xlabel
from pandas import DataFrame
from seaborn import boxplot, histplot

from ..config import EMOTION_LABELS
from .save_figure import _save_figure


def plot_length_distribution (df : DataFrame, path : Path) -> None:
    figure(figsize=(7, 4))
    histplot(df["n_words"], bins=60)
    title("Message length (words)")
    xlabel("number of words")
    _save_figure(path, "length_distribution.png")


def plot_length_per_emotion (df : DataFrame, path : Path) -> None:
    figure(figsize=(8, 4))
    boxplot(
        data=df.assign(emotion=df["label"].map(EMOTION_LABELS)),
        x="emotion",
        y="n_words",
        order=list(EMOTION_LABELS.values()),
    )
    title("Message length per emotion")
    _save_figure(path, "length_per_emotion.png")
