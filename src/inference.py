from keras import Model
from numpy import ndarray
from pandas import Series
from tensorflow.keras.preprocessing.text import Tokenizer

from .config import EMOTION_LABELS, MAX_LENGTH, VOCAB_SIZE
from .data.preprocess import normalise_text
from .feature_engineering.tokenize import tokenize_texts

FINAL_MODEL = "skipgram_lstm"  # chosen in notebook 05 (best test Macro-F1 and anger recall)
MIN_WORDS = 3

# first proposal of business actions, to be confirmed with the client brief
BUSINESS_ACTIONS = {
    "sadness" : "Reply with empathy, offer help and follow up within 24 h.",
    "joy" : "Thank the customer and invite a review or a referral.",
    "love" : "Recognise the loyalty: thank the customer and offer a loyalty reward.",
    "anger" : "Urgent: escalate to a senior agent and call back quickly.",
    "fear" : "Reassure the customer, explain the next steps and give a direct contact.",
    "surprise" : "Check what surprised the customer and clarify (good or bad surprise).",
}


def check_text (text : str) -> str | None:
    """Return an error message if the text cannot be analysed, else None."""
    clean = normalise_text(text)
    if not clean:
        return "The message is empty or has no letters."
    if len(clean.split()) < MIN_WORDS:
        return f"The message is too short (at least {MIN_WORDS} words needed)."
    return None


def oov_share (text : str, tokenizer : Tokenizer) -> float:
    """Share of the message words that the model does not know."""
    words = normalise_text(text).split()
    if not words:
        return 1.0
    unknown = [word for word in words if tokenizer.word_index.get(word, VOCAB_SIZE) >= VOCAB_SIZE]
    return len(unknown) / len(words)


def predict_emotions (texts : list[str], model : Model, tokenizer : Tokenizer) -> ndarray:
    """Same pipeline as training: normalise, tokenize, pad (MAX_LENGTH), predict. Returns (n, 6)."""
    clean = Series([normalise_text(text) for text in texts])
    return model.predict(tokenize_texts(tokenizer, clean), verbose=0)


def label_name (index : int) -> str:
    return EMOTION_LABELS[int(index)]