from io import StringIO
from pathlib import Path
from sys import path

path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "src" can be imported

import streamlit as st
from keras.models import load_model
from pandas import DataFrame, read_csv

from src.config import EMOTION_LABELS, MODELS_PATH
from src.data.load_data import load_tokenizer
from src.inference import (
    BUSINESS_ACTIONS,
    FINAL_MODEL,
    check_text,
    label_name,
    oov_share,
    predict_emotions,
)

st.set_page_config(page_title="EmotiSense", page_icon="💬")


@st.cache_resource
def load_artifacts ():
    model = load_model(MODELS_PATH / f"{FINAL_MODEL}.keras")
    tokenizer = load_tokenizer(MODELS_PATH / "tokenizer.json")
    return model, tokenizer


def show_prediction (text : str, probabilities, tokenizer) -> None:
    best = int(probabilities.argmax())
    emotion = label_name(best)
    st.subheader(f"Emotion: {emotion} ({probabilities[best]:.0%})")
    st.info(f"Recommended action: {BUSINESS_ACTIONS[emotion]}")
    st.bar_chart(
        DataFrame({"probability" : probabilities}, index=list(EMOTION_LABELS.values())),
    )
    if oov_share(text, tokenizer) > 0.3:
        st.warning("Many words of this message are unknown to the model, the result may be unreliable.")
    if probabilities[best] < 0.6:
        st.warning("The model is not very sure about this message.")


def read_uploaded_file (uploaded) -> list[str]:
    content = uploaded.getvalue().decode("utf-8", errors="replace")
    if uploaded.name.lower().endswith(".csv"):
        table = read_csv(StringIO(content))
        if "text" not in table.columns:
            raise ValueError("The CSV file needs a column named 'text'.")
        return table["text"].dropna().astype(str).tolist()
    return [line for line in content.splitlines() if line.strip()]


st.title("EmotiSense")
st.caption("Detect the emotion in a customer message (sadness, joy, love, anger, fear, surprise).")

try:
    model, tokenizer = load_artifacts()
except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()

tab_text, tab_file = st.tabs(["One message", "File (.txt or .csv)"])

with tab_text:
    text = st.text_area("Customer message", height=120, placeholder="i feel so lonely since the order never arrived")
    if st.button("Analyse", type="primary"):
        problem = check_text(text)
        if problem:
            st.error(problem)
        else:
            show_prediction(text, predict_emotions([text], model, tokenizer)[0], tokenizer)

with tab_file:
    uploaded = st.file_uploader("One message per line (.txt) or a 'text' column (.csv)", type=["txt", "csv"])
    if uploaded is not None:
        try:
            messages = read_uploaded_file(uploaded)
        except Exception as error:
            st.error(f"The file could not be read: {error}")
            messages = []
        valid = [message for message in messages if check_text(message) is None]
        if messages and not valid:
            st.error("No usable message found in the file.")
        elif valid:
            if len(valid) < len(messages):
                st.warning(f"{len(messages) - len(valid)} empty or too short messages were skipped.")
            probabilities = predict_emotions(valid, model, tokenizer)
            result = DataFrame({
                "message" : valid,
                "emotion" : [label_name(index) for index in probabilities.argmax(axis=1)],
                "confidence" : probabilities.max(axis=1).round(3),
                "action" : [BUSINESS_ACTIONS[label_name(index)] for index in probabilities.argmax(axis=1)],
            })
            st.dataframe(result, use_container_width=True)
            st.bar_chart(result["emotion"].value_counts())
            st.download_button("Download results (.csv)", result.to_csv(index=False), "emotisense_results.csv", "text/csv")