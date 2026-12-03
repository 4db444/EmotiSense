from re import sub

from pandas import DataFrame


def _remove_apostrophes (text : str) -> str:
    return sub(r"['’]", "", text)


def _remove_non_letters (text : str) -> str:
    return sub(r"[^a-z\s]", " ", text)


def _collapse_spaces (text : str) -> str:
    return sub(r"\s+", " ", text).strip()


def normalise_text (text : str) -> str:
    text = text.lower()
    text = _remove_apostrophes(text)
    text = _remove_non_letters(text)
    return _collapse_spaces(text)


def normalise_texts (df : DataFrame) -> DataFrame:
    df = df.copy()
    df["text_clean"] = df["text"].map(normalise_text)
    return df


def add_n_words (df : DataFrame) -> DataFrame:
    if "n_words" not in df.columns:
        df["n_words"] = df["text"].str.split().str.len()
    return df


def remove_contradictory_texts (df : DataFrame, texts : list[str]) -> DataFrame:
    return df[~df["text"].isin(texts)]


def clean_dataframe (df : DataFrame, bad_texts : list[str]) -> DataFrame:
    df = remove_contradictory_texts(df, bad_texts)
    df = df.drop_duplicates()
    return df
