from json import dumps
from pathlib import Path
from time import perf_counter

from keras import Model
from keras.callbacks import EarlyStopping, History
from keras.utils import set_random_seed
from numpy import argmax, ndarray

from ..config import BATCH_SIZE, EARLY_STOPPING_PATIENCE, EPOCHS, RANDOM_SEED


def train_model (
    model : Model,
    x_train : ndarray,
    y_train : ndarray,
    x_validation : ndarray,
    y_validation : ndarray,
    class_weights : dict[int, float],
    epochs : int = EPOCHS,
) -> tuple[History, float]:
    """Train with class weights and early stopping. Returns (history, seconds)."""
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
    )
    start = perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=2,
    )
    return history, perf_counter() - start


def set_seed () -> None:
    """Fix the random seeds (python, numpy, tensorflow) for reproducible runs."""
    set_random_seed(RANDOM_SEED)


def summarise_run (model : Model, history : History, seconds : float) -> dict:
    val_loss = history.history["val_loss"]
    best_epoch = int(argmax([-loss for loss in val_loss]))
    return {
        "model" : model.name,
        "parameters" : int(model.count_params()),
        "epochs_run" : len(val_loss),
        "best_epoch" : best_epoch + 1,
        "best_val_loss" : float(val_loss[best_epoch]),
        "best_val_accuracy" : float(history.history["val_accuracy"][best_epoch]),
        "train_seconds" : round(seconds, 1),
        "history" : {name : [float(v) for v in values] for name, values in history.history.items()},
    }


def save_run (summary : dict, path : Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{summary['model']}_run.json").write_text(dumps(summary, indent=2))
