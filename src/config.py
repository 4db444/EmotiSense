from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# data paths
RAW_DATA_FILE = "dair-ai.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"
FIGURES_PATH = PROJECT_ROOT / "figures"
MODELS_PATH = PROJECT_ROOT / "models"

RANDOM_SEED = 42

TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
VOCAB_SIZE = 20000  # the 20k most frequent train words cover 98.85% of tokens
MAX_LENGTH = 41  # 95th percentile of message lengths from the EDA
OOV_TOKEN = "<OOV>"
PADDING = "post"
TRUNCATING = "post"
VOCAB_COVERAGE_SIZES = (5000, 10000, 20000, 30000)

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

# models (same values for every model so the comparison is fair)
EMBEDDING_DIM = 64
RNN_UNITS = 64
DROPOUT = 0.3
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
EPOCHS = 10
EARLY_STOPPING_PATIENCE = 2
REPORTS_PATH = PROJECT_ROOT / "reports"

# Word2Vec (CBOW and Skip-Gram use the same settings, only sg changes)
W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_EPOCHS = 10
W2V_WORKERS = 1  # 1 worker = same result every run (more workers are faster but not reproducible)
