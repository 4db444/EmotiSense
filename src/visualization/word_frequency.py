from pathlib import Path

from matplotlib.pyplot import subplots
from pandas import DataFrame
from seaborn import barplot
from wordcloud import WordCloud

from ..config import DISPLAY_STOPWORDS, EMOTION_LABELS, RANDOM_SEED
from ..data.explore import top_words_by_emotion, word_frequencies_by_emotion
from .save_figure import _save_figure


def plot_top_words_by_emotion (
    df : DataFrame,
    path : Path,
    labels : dict[int, str] = EMOTION_LABELS,
    stopwords : set[str] = DISPLAY_STOPWORDS,
    n : int = 10,
) -> None:
    _, axes = subplots(2, 3, figsize=(14, 7))
    for ax, (label, name) in zip(axes.ravel(), labels.items()):
        words, frequencies = zip(*top_words_by_emotion(df, label, n, stopwords))
        barplot(x=list(frequencies), y=list(words), ax=ax)
        ax.set_title(name)
    _save_figure(path, "top_words_per_emotion.png")


def plot_wordclouds (
    df : DataFrame,
    path : Path,
    labels : dict[int, str] = EMOTION_LABELS,
    stopwords : set[str] = DISPLAY_STOPWORDS,
) -> None:
    _, axes = subplots(2, 3, figsize=(14, 7))
    for ax, (label, name) in zip(axes.ravel(), labels.items()):
        frequencies = word_frequencies_by_emotion(df, label, stopwords)
        cloud = WordCloud(
            width=500,
            height=300,
            background_color="white",
            random_state=RANDOM_SEED,
        ).generate_from_frequencies(frequencies)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(name)
        ax.axis("off")
    _save_figure(path, "wordclouds.png")
