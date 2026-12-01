from src.config import RAW_DATA_FILE, RAW_DATA_PATH

from datasets import load_dataset

ds = load_dataset("dair-ai/emotion", "unsplit")

df = ds["train"].to_pandas()

df.to_csv(RAW_DATA_PATH / RAW_DATA_FILE, index=False)
