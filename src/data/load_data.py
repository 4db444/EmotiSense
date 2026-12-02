from pathlib import Path

from pandas import DataFrame, read_csv


def load_data (path : Path) -> DataFrame:
    return read_csv(path)
