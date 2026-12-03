from pandas import DataFrame
from sklearn.model_selection import train_test_split

from ..config import RANDOM_SEED, TEST_SIZE, VALIDATION_SIZE
from .explore import label_shares


def _split (df : DataFrame, test_size : float) -> tuple[DataFrame, DataFrame]:
    return train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=RANDOM_SEED,
    )


def split_data (df : DataFrame) -> dict[str, DataFrame]:
    train, remaining = _split(df, TEST_SIZE + VALIDATION_SIZE)
    validation, test = _split(remaining, TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE))
    return {"train" : train, "validation" : validation, "test" : test}


def summarise_splits (splits : dict[str, DataFrame]) -> DataFrame:
    total = sum(len(part) for part in splits.values())
    rows = []
    for name, part in splits.items():
        row = {
            "split" : name,
            "rows" : len(part),
            "share_%" : round(len(part) / total * 100, 1),
        }
        row.update({f"{label}_%" : share for label, share in label_shares(part).items()})
        rows.append(row)
    return DataFrame(rows)
