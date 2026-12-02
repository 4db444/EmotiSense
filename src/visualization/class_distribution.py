from pathlib import Path

from matplotlib.pyplot import figure, title
from pandas import DataFrame
from seaborn import barplot

from .save_figure import _save_figure


def plot_class_distribution (dist : DataFrame, path : Path) -> None:
    figure(figsize=(7, 4))
    barplot(data=dist, x="emotion", y="count")
    title("Number of messages per emotion")
    _save_figure(path, "class_distribution.png")
