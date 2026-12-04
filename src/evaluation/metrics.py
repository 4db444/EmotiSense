from pathlib import Path
from time import perf_counter

from json import loads

from keras import Model
from keras.models import load_model
from numpy import ndarray
from pandas import DataFrame, Series
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ..config import EMOTION_LABELS, MODELS_PATH, REPORTS_PATH

MODEL_NAMES = (
    "embedding_rnn",
    "embedding_lstm",
    "cbow_rnn",
    "cbow_lstm",
    "skipgram_rnn",
    "skipgram_lstm",
)
LABEL_IDS = list(EMOTION_LABELS)
LABEL_NAMES = list(EMOTION_LABELS.values())
NAME_TO_ID = {name : label for label, name in EMOTION_LABELS.items()}


def load_available_models (path : Path = MODELS_PATH) -> dict[str, Model]:
    """Load every trained model that exists in models/ (the others are skipped)."""
    models = {}
    for name in MODEL_NAMES:
        file = path / f"{name}.keras"
        if file.exists():
            models[name] = load_model(file)
    return models


def predict_probabilities (model : Model, x : ndarray, batch_size : int = 1024) -> ndarray:
    return model.predict(x, batch_size=batch_size, verbose=0)


def evaluate_predictions (y_true : ndarray, y_pred : ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_IDS, zero_division=0
    )
    return {
        "accuracy" : float(accuracy_score(y_true, y_pred)),
        "macro_f1" : float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1" : float(f1_score(y_true, y_pred, average="weighted")),
        "precision" : precision.tolist(),
        "recall" : recall.tolist(),
        "f1" : f1.tolist(),
        "support" : support.tolist(),
    }


def summary_table (results : dict[str, dict]) -> DataFrame:
    """One row per model: global metrics and the recall of anger and fear."""
    rows = []
    for name, result in results.items():
        rows.append({
            "model" : name,
            "accuracy" : result["accuracy"],
            "macro_f1" : result["macro_f1"],
            "weighted_f1" : result["weighted_f1"],
            "recall_anger" : result["recall"][NAME_TO_ID["anger"]],
            "recall_fear" : result["recall"][NAME_TO_ID["fear"]],
        })
    return DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def per_class_table (results : dict[str, dict]) -> DataFrame:
    """Precision, recall and F1 of every emotion for every model."""
    rows = []
    for name, result in results.items():
        for index, emotion in enumerate(LABEL_NAMES):
            rows.append({
                "model" : name,
                "emotion" : emotion,
                "precision" : result["precision"][index],
                "recall" : result["recall"][index],
                "f1" : result["f1"][index],
                "support" : result["support"][index],
            })
    return DataFrame(rows)


def confusion_matrices (y_true : ndarray, predictions : dict[str, ndarray]) -> dict[str, ndarray]:
    """Row-normalised confusion matrices: each row sums to 1 (share of the true emotion)."""
    return {
        name : confusion_matrix(y_true, y_pred, labels=LABEL_IDS, normalize="true")
        for name, y_pred in predictions.items()
    }


def most_confused_pairs (y_true : ndarray, y_pred : ndarray, top : int = 6) -> DataFrame:
    """The (true emotion -> predicted emotion) mistakes that happen most often."""
    counts = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    rows = []
    for i, true_name in enumerate(LABEL_NAMES):
        for j, predicted_name in enumerate(LABEL_NAMES):
            if i != j and counts[i, j] > 0:
                rows.append({
                    "true": true_name,
                    "predicted": predicted_name,
                    "messages": int(counts[i, j]),
                    "share_of_true_emotion_%": round(counts[i, j] / counts[i].sum() * 100, 2),
                })
    table = DataFrame(rows).sort_values("messages", ascending=False)
    return table.head(top).reset_index(drop=True)


def misclassified_examples (
    texts : Series,
    y_true : ndarray,
    y_pred : ndarray,
    probabilities : ndarray,
    true_emotion : str,
    predicted_emotion : str,
    n : int = 8,
) -> DataFrame:
    """Real messages of `true_emotion` predicted as `predicted_emotion`, most confident first."""
    mask = (y_true == NAME_TO_ID[true_emotion]) & (y_pred == NAME_TO_ID[predicted_emotion])
    examples = DataFrame({
        "text" : texts.to_numpy()[mask],
        "confidence" : probabilities[mask, NAME_TO_ID[predicted_emotion]].round(3),
    })
    return examples.sort_values("confidence", ascending=False).head(n).reset_index(drop=True)


def compare_groups (table : DataFrame, groups : dict[str, list[str]]) -> DataFrame:
    """Mean Macro-F1 of each group of models (only the models that have been trained)."""
    rows = []
    for group, names in groups.items():
        available = table[table["model"].isin(names)]
        rows.append({
            "group" : group,
            "models" : ", ".join(available["model"]) or "(not trained yet)",
            "mean_macro_f1" : round(available["macro_f1"].mean(), 4) if len(available) else None,
        })
    return DataFrame(rows)


def cost_table (
    models : dict[str, Model],
    x_sample : ndarray,
    models_path : Path = MODELS_PATH,
    reports_path : Path = REPORTS_PATH,
) -> DataFrame:
    """Parameters, training time, file size and inference speed of each model."""
    rows = []
    for name, model in models.items():
        report = reports_path / f"{name}_run.json"
        train_seconds = loads(report.read_text())["train_seconds"] if report.exists() else None
        start = perf_counter()
        model.predict(x_sample, batch_size=1024, verbose=0)
        elapsed = perf_counter() - start
        rows.append({
            "model" : name,
            "parameters" : int(model.count_params()),
            "train_seconds" : train_seconds,
            "file_mb" : round((models_path / f"{name}.keras").stat().st_size / 1024 / 1024, 1),
            "inference_ms_per_1000" : round(elapsed / len(x_sample) * 1000 * 1000, 1),
        })
    return DataFrame(rows)
