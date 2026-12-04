from collections import Counter

from pandas import DataFrame, Series

from ..config import DISPLAY_STOPWORDS, EMOTION_LABELS, NEGATION_WORDS, RANDOM_SEED


def _labels_per_text (df : DataFrame) -> Series:
    return df.groupby("text")["label"].nunique()


def summarise_quality (df : DataFrame) -> dict:
    labels_per_text = _labels_per_text(df)
    return {
        "missing_values" : df.isna().sum().to_dict(),
        "empty_texts" : int((df["text"].str.strip() == "").sum()),
        "duplicate_rows" : int(df.duplicated().sum()),
        "contradictory_texts" : int((labels_per_text > 1).sum()),
    }


def find_contradictory_texts (df : DataFrame) -> list[str]:
    labels_per_text = _labels_per_text(df)
    return labels_per_text[labels_per_text > 1].index.tolist()


def get_contradictory_rows (df : DataFrame, texts : list[str]) -> DataFrame:
    return df[df["text"].isin(texts)]


def _label_combination (labels : Series) -> str:
    return " + ".join(EMOTION_LABELS[i] for i in sorted(set(labels)))


def contradictory_pairs (bad_rows : DataFrame) -> Series:
    return bad_rows.groupby("text")["label"].apply(_label_combination).value_counts()


def contradictory_examples (bad_rows : DataFrame, n : int = 12) -> DataFrame:
    examples = bad_rows.sort_values("text").head(n).copy()
    examples["emotion"] = examples["label"].map(EMOTION_LABELS)
    return examples[["text", "emotion"]]


def label_distribution (df : DataFrame) -> DataFrame:
    counts = df["label"].value_counts().sort_index()
    return DataFrame({
        "emotion" : [EMOTION_LABELS[i] for i in counts.index],
        "count" : counts.values,
        "share_%" : (counts.values / len(df) * 100).round(1),
    })


def label_shares (df : DataFrame) -> Series:
    shares = (df["label"].value_counts(normalize=True).sort_index() * 100).round(1)
    return shares.rename(EMOTION_LABELS)


def summarise_length (df : DataFrame) -> Series:
    return df["n_words"].describe()


def length_quantiles (
    df : DataFrame,
    quantiles : tuple[float, ...] = (0.90, 0.95, 0.99),
) -> Series:
    return df["n_words"].quantile(quantiles)


def count_short_messages (df : DataFrame, max_words : int = 2) -> int:
    return int((df["n_words"] <= max_words).sum())


def count_long_messages (df : DataFrame, max_words : int = 41) -> int:
    return int((df["n_words"] > max_words).sum())


def word_counts (df : DataFrame) -> Counter:
    return Counter(word for text in df["text"] for word in text.split())


def summarise_vocabulary (counts : Counter) -> dict:
    total_words = sum(counts.values())
    return {
        "total_words" : total_words,
        "vocabulary_size" : len(counts),
        "min_frequency" : {
            min_freq : sum(1 for count in counts.values() if count >= min_freq)
            for min_freq in (2, 5, 10)
        },
        "coverage" : {
            n : sum(count for _, count in counts.most_common(n)) / total_words
            for n in (5000, 10000, 20000)
        },
    }


def word_frequencies_by_emotion (
    df : DataFrame,
    label : int,
    stopwords : set[str] = DISPLAY_STOPWORDS,
) -> Counter:
    return Counter(
        word
        for text in df.loc[df["label"] == label, "text"]
        for word in text.split()
        if word not in stopwords
    )


def top_words_by_emotion (
    df : DataFrame,
    label : int,
    n : int = 10,
    stopwords : set[str] = DISPLAY_STOPWORDS,
) -> list[tuple[str, int]]:
    return word_frequencies_by_emotion(df, label, stopwords).most_common(n)


def sample_texts_by_emotion (
    df : DataFrame,
    n : int = 5,
    seed : int = RANDOM_SEED,
) -> dict[str, list[str]]:
    return {
        name : df[df["label"] == label]["text"].sample(n, random_state=seed).tolist()
        for label, name in EMOTION_LABELS.items()
    }


def negation_counts (df : DataFrame) -> Series:
    return Series({
        word : int(df["text"].str.contains(rf"\b{word}\b").sum())
        for word in NEGATION_WORDS
    })
