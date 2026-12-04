from json import loads
from pathlib import Path

from pandas import DataFrame, read_csv
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json


def load_data (path : Path) -> DataFrame:
    return read_csv(path)


def load_tokenizer (path : Path) -> Tokenizer:
    return tokenizer_from_json(path.read_text())


def load_preprocessing_params (path : Path) -> dict:
    return loads(path.read_text())
