from collections import Counter

from numpy import mean, median, ndarray, percentile
from pandas import Series
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from ..config import (
    MAX_LENGTH,
    OOV_TOKEN,
    PADDING,
    TRUNCATING,
    VOCAB_COVERAGE_SIZES,
    VOCAB_SIZE,
)


def fit_tokenizer (texts : Series) -> Tokenizer:
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN, lower=False, filters="")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def encode_texts (tokenizer : Tokenizer, texts : Series) -> list[list[int]]:
    return tokenizer.texts_to_sequences(texts)


def pad_encoded_texts (sequences : list[list[int]]) -> ndarray:
    return pad_sequences(
        sequences,
        maxlen=MAX_LENGTH,
        padding=PADDING,
        truncating=TRUNCATING,
    )


def tokenize_texts (tokenizer : Tokenizer, texts : Series) -> ndarray:
    return pad_encoded_texts(encode_texts(tokenizer, texts))


def _token_counts (texts : Series) -> Counter:
    return Counter(word for text in texts for word in text.split())


def vocabulary_coverage (
    texts : Series,
    sizes : tuple[int, ...] = VOCAB_COVERAGE_SIZES,
) -> dict[int, float]:
    counts = _token_counts(texts)
    total = sum(counts.values())
    frequencies = sorted(counts.values(), reverse=True)
    return {size : sum(frequencies[:size]) / total for size in sizes}


def summarise_sequences (
    sequences : list[list[int]],
    max_length : int = MAX_LENGTH,
) -> dict:
    lengths = [len(sequence) for sequence in sequences]
    too_long = sum(length > max_length for length in lengths)
    return {
        "mean_length" : float(mean(lengths)),
        "median_length" : float(median(lengths)),
        "p95_length" : float(percentile(lengths, 95)),
        "max_length" : int(max(lengths)),
        "truncated" : int(too_long),
        "truncated_share" : too_long / len(lengths),
    }


def summarise_oov (
    tokenizer : Tokenizer,
    texts : Series,
    vocab_size : int = VOCAB_SIZE,
) -> dict:
    total_tokens = 0
    oov_tokens = 0
    rows_with_oov = 0
    for text in texts:
        words = text.split()
        unknown = [word for word in words if tokenizer.word_index.get(word, vocab_size) >= vocab_size]
        total_tokens += len(words)
        oov_tokens += len(unknown)
        rows_with_oov += bool(unknown)
    return {
        "token_oov_rate" : oov_tokens / total_tokens,
        "rows_with_oov" : rows_with_oov,
        "rows_with_oov_share" : rows_with_oov / len(texts),
    }
