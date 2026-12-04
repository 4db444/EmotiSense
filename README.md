# EmotiSense

Automatic detection of the emotion in customer messages (sadness, joy, love, anger, fear, surprise), trained on the `dair-ai/emotion` dataset.

## Approach
Three embedding strategies x two recurrent architectures = six models:
Keras Embedding (random init), Word2Vec CBOW, Word2Vec Skip-Gram, each with SimpleRNN and LSTM.
Same pipeline, hyperparameters, class weights and seed for all models.

**Final model: Skip-Gram + LSTM** (test Macro-F1 0.9843, anger recall 0.9888). See `notebooks/05_evaluation.ipynb`.

## Setup
Python 3.13 is required (gensim has no package for 3.14).

```bash
uv sync
```

## Run the app
```bash
uv run streamlit run app/streamlit_app.py
```
Type a message, or upload a `.txt` (one message per line) or `.csv` (column `text`) file.

## Notebooks (run in this order)
1. `01_eda.ipynb` - exploration of the data
2. `02_preprocess.ipynb` - cleaning, split, tokenizer, padded arrays, class weights
3. `03_keras_embedding.ipynb` - Embedding + SimpleRNN / LSTM
4. `04_word2vec.ipynb` - Word2Vec CBOW / Skip-Gram + SimpleRNN / LSTM
5. `05_evaluation.ipynb` - test-set evaluation and choice of the final model

## Project layout
- `src/` - config, data, feature engineering, models, embeddings, evaluation, visualization, `inference.py`
- `app/streamlit_app.py` - the web app
- `models/` - final model, tokenizer and preprocessing parameters
- `reports/`, `figures/` - run summaries and charts

## Known limits
Labels in the dataset come from keywords, so negations are mishandled ("not happy" can be predicted as joy).
Real customer messages would need labelled data and a retrain with the same pipeline.
