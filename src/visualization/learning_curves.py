from pathlib import Path

from matplotlib.pyplot import subplots

from .save_figure import _save_figure


def plot_learning_curves (summary : dict, path : Path) -> None:
    """Loss and accuracy of train vs validation, one chart each."""
    history = summary["history"]
    epochs = range(1, len(history["loss"]) + 1)
    _, (ax_loss, ax_accuracy) = subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history["loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_title(f"{summary['model']} - loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.legend()

    ax_accuracy.plot(epochs, history["accuracy"], label="train")
    ax_accuracy.plot(epochs, history["val_accuracy"], label="validation")
    ax_accuracy.set_title(f"{summary['model']} - accuracy")
    ax_accuracy.set_xlabel("epoch")
    ax_accuracy.legend()

    _save_figure(path, f"learning_curves_{summary['model']}.png")
