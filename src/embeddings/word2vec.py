from gensim.models import Word2Vec
from numpy import float32, ndarray, zeros
from numpy.random import default_rng
from pandas import DataFrame
from tensorflow.keras.preprocessing.text import Tokenizer

from ..config import (
    EMBEDDING_DIM,
    RANDOM_SEED,
    VOCAB_SIZE,
    W2V_EPOCHS,
    W2V_MIN_COUNT,
    W2V_WINDOW,
    W2V_WORKERS,
)


def train_word2vec (
    sentences : list[list[str]],
    skip_gram : bool,
    epochs : int = W2V_EPOCHS,
) -> Word2Vec:
    """Train Word2Vec on the TRAIN sentences only.

    skip_gram=False : CBOW (predict a word from its context words).
    skip_gram=True  : Skip-Gram (predict the context words from a word).
    """
    return Word2Vec(
        sentences=sentences,
        vector_size=EMBEDDING_DIM,
        window=W2V_WINDOW,
        min_count=W2V_MIN_COUNT,
        sg=int(skip_gram),
        workers=W2V_WORKERS,
        epochs=epochs,
        seed=RANDOM_SEED,
    )


def build_embedding_matrix (model : Word2Vec, tokenizer : Tokenizer) -> tuple[ndarray, dict]:
    """Matrix (VOCAB_SIZE, EMBEDDING_DIM) aligned with the Keras vocabulary.

    Row i holds the Word2Vec vector of the word whose Keras id is i.
    - row 0 (padding) is all zeros;
    - words missing from Word2Vec (and the <OOV> row) get small random values.
    """
    rng = default_rng(RANDOM_SEED)
    matrix = rng.uniform(-0.05, 0.05, size=(VOCAB_SIZE, EMBEDDING_DIM)).astype(float32)
    matrix[0] = 0.0

    found = 0
    found_tokens = 0
    total_words = 0
    total_tokens = 0
    for word, index in tokenizer.word_index.items():
        if index < 2 or index >= VOCAB_SIZE:  # skip padding, <OOV> and words cut by num_words
            continue
        count = tokenizer.word_counts.get(word, 0)
        total_words += 1
        total_tokens += count
        if word in model.wv:
            matrix[index] = model.wv[word]
            found += 1
            found_tokens += count

    stats = {
        "vocabulary_words" : total_words,
        "found_in_word2vec" : found,
        "missing" : total_words - found,
        "word_coverage" : found / total_words,
        "token_coverage" : found_tokens / total_tokens,
    }
    return matrix, stats


def nearest_words (model : Word2Vec, words : list[str], topn : int = 5) -> DataFrame:
    """The closest words (cosine similarity) for each query word."""
    rows = []
    for word in words:
        if word in model.wv:
            neighbours = ", ".join(w for w, _ in model.wv.most_similar(word, topn=topn))
        else:
            neighbours = "(not in the Word2Vec vocabulary)"
        rows.append({"word" : word, "nearest words" : neighbours})
    return DataFrame(rows)
