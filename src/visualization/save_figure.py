from pathlib import Path

from matplotlib.pyplot import close, savefig, show, tight_layout


def _save_figure (path : Path, name : str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    tight_layout()
    savefig(path / name, dpi=150)
    show()
    close()
