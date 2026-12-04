from numpy import load

from ..config import MODELS_PATH, PROCESSED_DATA_PATH
from ..data.load_data import load_preprocessing_params


def load_training_data () -> dict:
    """Load the arrays and class weights saved by notebook 02."""
    data = {}
    for split in ("train", "validation", "test"):
        data[f"x_{split}"] = load(PROCESSED_DATA_PATH / f"x_{split}.npy")
        data[f"y_{split}"] = load(PROCESSED_DATA_PATH / f"y_{split}.npy")

    params = load_preprocessing_params(MODELS_PATH / "preprocessing_params.json")
    data["class_weights"] = {int(label) : weight for label, weight in params["class_weights"].items()}
    return data
