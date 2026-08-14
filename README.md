# 🎬 IMDb Movie Review Sentiment Analysis

Classifies movie reviews as positive or negative, comparing two genuinely
different ways of turning text into numbers: classical TF-IDF + Logistic
Regression, and a neural embedding model — served through a Streamlit app
that shows predictions from both, side by side.

## Overview

| | |
|---|---|
| **Task** | Binary text classification |
| **Models compared** | TF-IDF + Logistic Regression **vs.** Embedding + GlobalAvgPool + Dense (Keras) |
| **Dataset** | IMDb, 50,000 movie reviews (perfectly balanced) |
| **Winner** | **TF-IDF + Logistic Regression** — 90.4% accuracy, 0.965 ROC-AUC |
| **Runner-up** | Embedding NN — 88.5% accuracy, 0.956 ROC-AUC |

## The headline result, and why it's not a bug

The classical model won on **every single metric**. That's a real,
well-documented pattern in NLP, not a broken neural net: the embedding
layer here is trained **from scratch** on only ~40K reviews, with no
pretrained semantic knowledge to draw on. TF-IDF + Logistic Regression, by
contrast, is a mature, well-understood method that's famously strong for
this exact task. This is the same "use the simplest model that
appropriately solves the problem" lesson from Project 2 — showing up again
in a completely different domain. Beating this baseline would need either
pretrained embeddings (GloVe/Word2Vec) or a more expressive sequence model
that can use word *order*, not just word *presence* — which is exactly
what Project 6's LSTM will add.

| Metric | TF-IDF + LogReg | Embedding NN |
|---|---|---|
| Accuracy | **0.9036** | 0.8846 |
| Precision | 0.8932 | **0.9084** |
| Recall | **0.9176** | 0.8565 |
| F1 | **0.9053** | 0.8817 |
| ROC-AUC | **0.9654** | 0.9560 |

Worth noting: the embedding model actually has *higher precision* than
TF-IDF — when it says "positive," it's right more often. But its recall is
much lower (0.86 vs 0.92), meaning it misses more actual positive reviews
than it should. Different models, different error trade-offs — not just
"one number bigger than the other."

## Dataset

The classic IMDb 50K review dataset (25,000 positive / 25,000 negative,
originally from Stanford's Large Movie Review Dataset). Real cleanup was
needed, not assumed away:

- **418 duplicate reviews (0.8%)** — dropped before the train/test split,
  so the same review can't leak across both sides.
- **58.4% of reviews contained raw `<br />` HTML tags** — stripped by
  `text_preprocessing.py`, shared by both `train.py` and `app.py` so
  training and serving can never clean text differently.

## Architecture

```
Raw review text
        ↓
text_preprocessing.py: strip HTML, collapse whitespace
        ↓
        ├─────────────────────────┬─────────────────────────────┐
        ↓                         ↓                              
  TfidfVectorizer            TextVectorization                   
  (20K vocab, 1-2 grams)     (20K vocab, seq_len=250)            
        ↓                         ↓                              
  LogisticRegression         Embedding(32) → GlobalAvgPool       
        ↓                         ↓ → Dense(32, relu) → Dropout  
        ↓                         ↓ → Dense(1, sigmoid)          
        └───────────┬─────────────┘
                     ↓
         Predicted sentiment + confidence
```

One deliberate choice worth calling out: **no stopword removal for
TF-IDF.** sklearn's default English stopword list includes "not", "no",
and "never" — exactly the words that flip a sentence's meaning. Stripping
them would throw away the signal sentiment analysis needs most. TF-IDF's
own IDF term already down-weights truly uninformative common words like
"the" and "a" without an explicit list, and `ngram_range=(1,2)` lets
phrases like "not good" survive as one feature instead of being lost as
two separately-weak words.

## Results

**Every prediction word, ranked by learned importance** (this is what
"explainable" actually looks like for a linear model — not an
approximation, the literal learned coefficient for each of 20,000
features):

![Top words](screenshots/top_words.png)

Completely sensible on inspection — and notice `the best` / `the worst`
made the list as bigrams, exactly the phrase-level signal unigrams alone
would miss.

**ROC curves, both models on the same axes:**

![ROC curves](screenshots/roc_curves.png)

TF-IDF's curve sits consistently above the embedding model's across the
entire threshold range, not just at 0.5 — confirming the AUC gap is real,
not a threshold artifact.

**Neural network training curve** — the same overfitting pattern from
Project 1's MNIST model, showing up again in a different architecture:

![Training history](screenshots/training_history.png)

Validation loss bottoms out around epoch 4-5 while training loss keeps
falling — classic overfitting. `EarlyStopping(patience=2,
restore_best_weights=True)` caught it and rolled back to the best epoch
automatically rather than needing a manually-chosen epoch count.

**Confusion matrices, side by side:**

![Confusion matrices](screenshots/confusion_matrices.png)

Both models make well-balanced errors across classes — neither is
secretly biased toward predicting one sentiment more than the other.

**Vocabulary flavor** (general word frequency — a different, weaker signal
than the coefficient plot above; see the note in `train.py` on why generic
movie-review words needed extra filtering to let sentiment words surface
at all):

![Positive wordcloud](screenshots/wordcloud_positive.png)
![Negative wordcloud](screenshots/wordcloud_negative.png)

## The App's Interpretability Feature

For the TF-IDF model, the app decomposes any prediction into exactly which
words in *that specific review* pushed the score up or down, and by how
much. This isn't an approximation (no LIME/SHAP needed) — a linear model's
score **is** the sum of `(word's TF-IDF value × its coefficient)` across
every word present, so showing that sum term-by-term is exact. The
embedding model can't offer this as directly, since it averages learned
vectors rather than scoring each word independently — a genuine,
explainable trade-off between the two approaches, not just a missing
feature.

## Known Limitations

- **TF-IDF has no notion of word order beyond adjacent bigrams.** "Not as
  bad as I expected" and "not as good as I expected" share almost the same
  unigram bag; only the captured bigrams distinguish them at all.
- **The embedding model was trained from scratch**, not with pretrained
  vectors — its 89% is a fair result for that constraint, not a ceiling on
  what embeddings can do in general.
- **Both models cap at 250 tokens** for the neural model / whatever TF-IDF
  captures in its top-20K vocabulary — very long, meandering reviews may
  lose signal that appears late in the text.
- **Sarcasm and mixed reviews are genuinely hard** for both approaches —
  try the "Mixed review" example in the app and see how confident (or not)
  each model is.

## Project Structure

```
imdb-sentiment-analysis/
├── text_preprocessing.py        # Shared text cleaning (train.py + app.py both import this)
├── train.py                     # Downloads data, trains + compares both models
├── app.py                       # Streamlit app: predicts with either model, explains TF-IDF predictions
├── data/
│   └── imdb_reviews.csv          # Cached automatically on first run (gitignored -- 64MB)
├── models/
│   ├── tfidf_logreg.joblib
│   └── embedding_nn.keras
├── metrics.json                  # Full comparison, written by train.py
├── requirements.txt
├── .gitignore
├── README.md
├── notebooks/
│   └── exploration.ipynb         # Not built yet
└── screenshots/
    ├── review_length_distribution.png
    ├── wordcloud_positive.png
    ├── wordcloud_negative.png
    ├── top_words.png
    ├── training_history.png
    ├── roc_curves.png
    └── confusion_matrices.png
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train both models (downloads + caches the 64MB dataset on first run;
#    full run takes roughly 1-2 minutes on CPU)
python train.py

# 3. Launch the app
streamlit run app.py
```

Optional flags: `--test-size`, `--random-state`, `--epochs` (neural model
only — TF-IDF + LogReg has no epoch count).

**Try in the app:** paste a genuinely mixed review (praising visuals,
criticizing pacing) and compare both models' confidence — this is where
you'll see the real difference between the two approaches, not just on the
clear-cut examples.

**Common issues:**
- `models/tfidf_logreg.joblib not found` → run `python train.py` first,
  and run `streamlit run app.py` from inside `imdb-sentiment-analysis/`.
- First `train.py` run needs internet access for the initial 64MB
  download; every run after uses the local cache in `data/`.
- If `tensorflow-cpu` fails to install, plain `tensorflow` works
  identically on a CPU-only machine — just slightly larger to download.

## Tech Stack

Python · scikit-learn · TensorFlow/Keras · pandas · NumPy · Matplotlib ·
WordCloud · Streamlit · joblib

## Key Engineering Decisions

- **Shared `text_preprocessing.py`**: identical HTML-stripping logic in
  training and serving — the same training/serving-skew prevention
  pattern as `features.py` in Project 3, now applied to text.
- **No stopword removal for TF-IDF**: a deliberate choice to preserve
  negation words, not an oversight (see Architecture section above).
- **Vocabulary fit on training data only**: both `TfidfVectorizer` and
  `TextVectorization` build their vocabularies from `X_train` alone —
  the same no-leakage principle as fitting `StandardScaler` only on
  training data in Projects 2 and 3, applied to text tokenization instead
  of numeric scaling.
- **Deduplication before splitting**: prevents a review from appearing in
  both train and test, which would silently inflate test accuracy.
- **EarlyStopping with `restore_best_weights=True`**: lets the neural
  model train past its optimal point without manually guessing the right
  epoch count, then automatically rolls back.
- **`tf.keras.utils.set_random_seed()`**: sklearn's `random_state`
  doesn't cover TensorFlow — without an explicit seed, the neural model's
  results genuinely changed between identical reruns (caught by actually
  rerunning `train.py` twice and diffing the output before shipping this).
  Now both halves of the pipeline are fully reproducible, not just the
  classical one.
- **Control characters stripped from raw text**: 1,573 reviews (3.1% of
  the dataset) contain stray control characters — almost certainly
  mojibake from an encoding mismatch somewhere in this dataset's history,
  long before this project touched it. Left in, they crashed Keras's
  model-saving code on Windows (which opens files using the OS's default
  text encoding rather than UTF-8). `text_preprocessing.py` strips these
  at the source rather than patching every downstream tool that might
  choke on them — the more robust fix, and one that would have been
  needed eventually regardless of the Windows-specific symptom that
  surfaced it first.
- **Exact per-prediction interpretability**: the app decomposes the
  TF-IDF model's score term-by-term for whatever text the user enters —
  built once as a general result to be honest, not to flatter one
  cherry-picked example.

---

*Part of a 7-project AI/ML portfolio building toward AI/ML Engineer
internship readiness. Project 1: MNIST Digit Recognition (dense neural
network). Project 2: Iris Flower Classification (multiclass logistic
regression). Project 3: California House Price Prediction (regression,
Ridge/Lasso).*
