from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# data paths
RAW_DATA_FILE = "dair-ai.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
FIGURES_PATH = PROJECT_ROOT / "figures"

RANDOM_SEED = 42

EMOTION_LABELS = {
    0 : "sadness",
    1 : "joy",
    2 : "love",
    3 : "anger",
    4 : "fear",
    5 : "surprise",
}

# only for the frequency charts; the real preprocessing keeps every word
DISPLAY_STOPWORDS = {
    "i", "a", "an", "the", "and", "to", "of", "it", "is", "in", "that", "my", "me", "was",
    "so", "for", "with", "this", "but", "be", "have", "on", "as", "am", "are", "at",
    "feel", "feeling", "felt", "im", "ive", "s", "t", "just", "like", "or", "about",
}

NEGATION_WORDS = ("not", "no", "never", "dont", "cant", "wont", "didnt", "isnt", "nothing")
