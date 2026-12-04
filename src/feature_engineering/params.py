from pandas import DataFrame
from tensorflow.keras.preprocessing.text import Tokenizer

from ..config import (
    EMOTION_LABELS,
    MAX_LENGTH,
    OOV_TOKEN,
    PADDING,
    RANDOM_SEED,
    TEST_SIZE,
    TRUNCATING,
    VALIDATION_SIZE,
    VOCAB_SIZE,
)


def build_preprocessing_params (
    tokenizer : Tokenizer,
    class_weights : dict[int, float],
    splits_summary : DataFrame | None = None,
) -> dict:
    return {
        "normalisation" : "lowercase, apostrophes removed, non-letters to spaces, spaces collapsed",
        "negations" : "kept (not, no, never, dont, cant, wont, didnt, isnt, nothing)",
        "vocab_size" : VOCAB_SIZE,
        "tokenizer_word_index_size" : len(tokenizer.word_index),
        "max_length" : MAX_LENGTH,
        "oov_token" : OOV_TOKEN,
        "padding" : PADDING,
        "truncating" : TRUNCATING,
        "random_seed" : RANDOM_SEED,
        "test_size" : TEST_SIZE,
        "validation_size" : VALIDATION_SIZE,
        "label_mapping" : {str(label) : name for label, name in EMOTION_LABELS.items()},
        "class_weights" : {str(label) : weight for label, weight in class_weights.items()},
        "splits" : None if splits_summary is None else splits_summary.to_dict(orient="records"),
    }
