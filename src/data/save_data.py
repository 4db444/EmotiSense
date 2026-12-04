from json import dumps
from pathlib import Path

from numpy import ndarray, save
from pandas import DataFrame
from tensorflow.keras.preprocessing.text import Tokenizer


def save_data (df : DataFrame, path : Path, name : str, index : bool = False) -> None:
    path.mkdir(parents=True, exist_ok=True)
    df.to_csv(path / f"{name}.csv", index=index)


def save_array (array : ndarray, path : Path, name : str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    save(path / f"{name}.npy", array)


def save_tokenizer (tokenizer : Tokenizer, path : Path, name : str = "tokenizer") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{name}.json").write_text(tokenizer.to_json())


def save_preprocessing_params (params : dict, path : Path, name : str = "preprocessing_params") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{name}.json").write_text(dumps(params, indent=2))
