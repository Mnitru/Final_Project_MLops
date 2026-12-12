# Inherited scripts (kept for reference, not used by the pipeline)

`Main_ML.py` (TF-IDF + Logistic Regression / Multinomial Naive Bayes) and `Main_DL.py` (LSTM)
are the scripts handed over with the project, unchanged. Their logic now lives in `src/`:

| Original | Now |
|---|---|
| cleaning, stop words, lemmatization (both scripts) | `src/bbc/text.py`, stage `prepare` |
| `CountVectorizer(ngram_range=(1, 2))` + `TfidfTransformer` | `src/features.py`, stage `features` |
| `LogisticRegression(C=2)`, `MultinomialNB()` | `src/bbc/models.py`, `conf/model/*.yaml`, stage `train` |
| Keras BiLSTM | `src/bbc/lstm.py` (PyTorch), `conf/model/lstm.yaml` |

Problems fixed on the way: hard-coded parameters and paths; no seed for the models; the LSTM
tokenizer fitted on all the data and the test set used for early stopping (leakage);
`Main_DL.py` maps capitalised labels (`'Sport'`) that do not exist in the data (labels are
lowercase), so every label became NaN; nothing was saved or recorded.
