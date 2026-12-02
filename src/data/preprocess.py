from pandas import DataFrame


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
