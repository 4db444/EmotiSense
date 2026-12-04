from pathlib import Path

from gensim.models import Word2Vec
from matplotlib.pyplot import subplots
from sklearn.decomposition import PCA

from .save_figure import _save_figure


def plot_embedding_projection (
    models : dict[str, Word2Vec],
    words : list[str],
    path : Path,
    filename : str = "word2vec_pca.png",
) -> None:
    """2D PCA projection of the same words for each Word2Vec model."""
    _, axes = subplots(1, len(models), figsize=(7 * len(models), 6))
    axes = [axes] if len(models) == 1 else list(axes)
    for ax, (name, model) in zip(axes, models.items()):
        kept = [word for word in words if word in model.wv]
        points = PCA(n_components=2).fit_transform([model.wv[word] for word in kept])
        ax.scatter(points[:, 0], points[:, 1])
        for word, (x, y) in zip(kept, points):
            ax.annotate(word, (x, y), fontsize=9)
        ax.set_title(f"{name} - PCA of {len(kept)} words")
    _save_figure(path, filename)
