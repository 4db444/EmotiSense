from numpy import ndarray
from pandas import Series
from tensorflow.keras.utils import to_categorical

from ..config import EMOTION_LABELS


def encode_labels (labels : Series) -> ndarray:
    label_to_id = {name : label for label, name in EMOTION_LABELS.items()}
    if labels.dtype.kind in "OUS":
        labels = labels.map(label_to_id)
    return labels.to_numpy(dtype="int64")


def one_hot_encode_labels (labels : Series) -> ndarray:
    return to_categorical(encode_labels(labels), num_classes=len(EMOTION_LABELS))


def compute_class_weights (labels : Series) -> dict[int, float]:
    counts = labels.value_counts().sort_index()
    total = len(labels)
    n_classes = len(counts)
    return {int(label) : float(total / (n_classes * count)) for label, count in counts.items()}
