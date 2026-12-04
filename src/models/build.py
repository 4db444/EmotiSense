from keras import Sequential
from keras.initializers import Constant
from keras.layers import LSTM, Dense, Dropout, Embedding, Input, SimpleRNN
from keras.optimizers import Adam
from numpy import ndarray

from ..config import (
    DROPOUT,
    EMBEDDING_DIM,
    EMOTION_LABELS,
    LEARNING_RATE,
    MAX_LENGTH,
    RNN_UNITS,
    VOCAB_SIZE,
)

RECURRENT_LAYERS = {"rnn" : SimpleRNN, "lstm" : LSTM}


def build_model (
    kind : str,
    embedding_matrix : ndarray | None = None,
    name : str | None = None,
) -> Sequential:
    """Embedding -> SimpleRNN or LSTM -> Dropout -> Dense(6, softmax).

    kind : "rnn" or "lstm". Only this layer changes, everything else is identical.
    embedding_matrix : optional (VOCAB_SIZE, EMBEDDING_DIM) matrix, e.g. from Word2Vec.
        If None, the embedding starts with random values (Keras Embedding, random init).
    name : model name, used for the saved files. Default: embedding_<kind>.
    """
    if kind not in RECURRENT_LAYERS:
        raise ValueError(f"kind must be one of {list(RECURRENT_LAYERS)}, got {kind!r}")

    initializer = "uniform" if embedding_matrix is None else Constant(embedding_matrix)

    model = Sequential(
        [
            Input(shape=(MAX_LENGTH,)),
            Embedding(
                input_dim=VOCAB_SIZE,
                output_dim=EMBEDDING_DIM,
                embeddings_initializer=initializer,
                mask_zero=True,
            ),
            RECURRENT_LAYERS[kind](RNN_UNITS),
            Dropout(DROPOUT),
            Dense(len(EMOTION_LABELS), activation="softmax"),
        ],
        name=name or f"embedding_{kind}",
    )
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
