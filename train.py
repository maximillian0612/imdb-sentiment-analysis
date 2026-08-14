"""
train.py
--------
PROJECT 4: IMDb Sentiment Analysis

TRAINING / EVALUATION SCRIPT ONLY. No Streamlit code lives here.

Trains and compares TWO fundamentally different text representations:

  Model A -- TF-IDF + Logistic Regression   (sparse, count-based, interpretable)
  Model B -- Embedding + GlobalAvgPool + Dense (dense, learned, Keras)

Both are evaluated on the SAME held-out test split for a fair comparison.

Outputs:
    models/tfidf_logreg.joblib
    models/embedding_nn.keras
    metrics.json
    screenshots/*.png (7 plots)

Run:
    python train.py
    python train.py --epochs 15 --test-size 0.25
"""

import argparse
import json
import locale
import sys
from datetime import datetime
from pathlib import Path

# Windows defaults text file writes to the system code page (cp1252) unless
# an encoding is explicitly given -- and this dataset has at least one review
# with a stray control character (likely mojibake from an earlier encoding
# mismatch) that cp1252 cannot represent. Keras's internal save code opens
# its vocabulary/config files without specifying an encoding, so on Windows
# it inherits cp1252 and crashes. Patching the OS's "preferred encoding" to
# UTF-8 fixes this at the root: UTF-8 can represent any Unicode code point,
# and every subsequent open() call in this process (including Keras's
# internal ones) that doesn't specify its own encoding will use this default
# instead of the Windows code page. This has no effect on Linux/macOS, which
# already default to UTF-8.
if sys.platform == "win32":
    locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
)
import joblib

import tensorflow as tf
from tensorflow.keras.layers import TextVectorization

from text_preprocessing import clean_text

DATA_PATH = Path("data/imdb_reviews.csv")
DATA_URL = "https://raw.githubusercontent.com/SK7here/Movie-Review-Sentiment-Analysis/master/IMDB-Dataset.csv"
MODELS_DIR = Path("models")
SCREENSHOTS_DIR = Path("screenshots")
METRICS_PATH = Path("metrics.json")
TFIDF_MODEL_PATH = MODELS_DIR / "tfidf_logreg.joblib"
NN_MODEL_PATH = MODELS_DIR / "embedding_nn.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IMDb sentiment analysis models.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    return parser.parse_args()


def load_data() -> pd.DataFrame:
    """Loads from local cache if present, else downloads and caches it."""
    if DATA_PATH.exists():
        print(f"Loading cached data from {DATA_PATH}")
        return pd.read_csv(DATA_PATH)
    print(f"Downloading data from {DATA_URL}")
    df = pd.read_csv(DATA_URL)
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Cached to {DATA_PATH}")
    return df


def load_and_clean_data() -> pd.DataFrame:
    df = load_data()

    print("=" * 60)
    print("DATA INSPECTION")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nClass balance:\n{df['sentiment'].value_counts()}")
    print(f"\nMissing values: {df.isnull().sum().sum()}")

    n_dupes = int(df["review"].duplicated().sum())
    print(f"\nDuplicate reviews: {n_dupes} ({n_dupes/len(df):.1%}) -- dropping before the "
          f"split so the same review can't end up in both train and test.")
    df = df.drop_duplicates(subset="review").reset_index(drop=True)

    n_html = int(df["review"].str.contains("<br", regex=False).sum())
    print(f"\nReviews containing raw HTML tags: {n_html} ({n_html/len(df):.1%}) -- cleaning now.")
    df["review"] = df["review"].apply(clean_text)

    print(f"\nFinal shape after cleaning: {df.shape}")
    return df


def plot_eda(df: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 5))
    for sentiment, color in [("positive", "seagreen"), ("negative", "firebrick")]:
        lengths = df[df["sentiment"] == sentiment]["review"].str.split().apply(len)
        plt.hist(lengths, bins=50, alpha=0.5, label=sentiment, color=color, range=(0, 600))
    plt.xlabel("Review length (words)")
    plt.ylabel("Count")
    plt.title("Review Length Distribution by Sentiment")
    plt.legend()
    path = SCREENSHOTS_DIR / "review_length_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {path}")

    # General English stopwords aren't enough here -- movie reviews (positive
    # AND negative alike) are dominated by genre-neutral vocabulary ("movie",
    # "character", "scene", "time"). Without filtering those too, the word
    # cloud just shows "what words appear in reviews" rather than anything
    # sentiment-specific. This is a DIFFERENT, weaker signal than the
    # coefficient plot below, which shows words that actually discriminate
    # between classes -- the word clouds are general vocabulary flavor only.
    neutral_movie_words = {
        "movie", "movies", "film", "films", "character", "characters", "story",
        "scene", "scenes", "time", "show", "watch", "watching", "watched", "way",
        "know", "thing", "things", "really", "much", "many", "well", "good", "bad",
        "one", "see", "seen", "say", "says", "said", "also", "even", "get", "gets",
        "got", "make", "makes", "made", "look", "looks", "looked", "will", "first",
        "part", "plot", "actor", "actors", "actress", "director", "something",
        "people", "life", "still", "little", "man", "woman", "back", "two", "lot",
        "though", "end", "ending", "DVD", "cast",
    }
    stopwords_set = set(w.lower() for w in STOPWORDS) | neutral_movie_words
    for sentiment, cmap in [("positive", "Greens"), ("negative", "Reds")]:
        subset = df[df["sentiment"] == sentiment]["review"]
        sample = subset.sample(min(5000, len(subset)), random_state=42)
        text_pool = " ".join(sample)
        wc = WordCloud(
            width=900, height=450, background_color="white",
            colormap=cmap, stopwords=stopwords_set, max_words=100,
        ).generate(text_pool)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Most Common Words -- {sentiment.capitalize()} Reviews")
        path = SCREENSHOTS_DIR / f"wordcloud_{sentiment}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {path}")


def evaluate_binary(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def plot_roc_curves(results: dict) -> None:
    plt.figure(figsize=(7, 6))
    for name, (y_true, y_proba) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random guessing")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    path = SCREENSHOTS_DIR / "roc_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_confusion_matrices(results: dict) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, (y_true, y_pred)) in zip(axes, results.items()):
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["negative", "positive"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "confusion_matrices.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_top_tfidf_words(pipeline: Pipeline, n: int = 15) -> None:
    """
    Because Logistic Regression is a linear model, EVERY word/phrase in the
    vocabulary has a single learned coefficient -- same interpretability
    principle as the coefficient plots in Projects 2 and 3, just applied to
    a ~20,000-dimensional feature space instead of 4 or 16.
    """
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]

    top_pos_idx = np.argsort(coefs)[-n:]
    top_neg_idx = np.argsort(coefs)[:n]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].barh(feature_names[top_pos_idx], coefs[top_pos_idx], color="seagreen")
    axes[0].set_title(f"Top {n} words/phrases -> POSITIVE")
    axes[0].set_xlabel("Coefficient")

    axes[1].barh(feature_names[top_neg_idx], coefs[top_neg_idx], color="firebrick")
    axes[1].set_title(f"Top {n} words/phrases -> NEGATIVE")
    axes[1].set_xlabel("Coefficient")

    plt.tight_layout()
    path = SCREENSHOTS_DIR / "top_words.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    print(f"\nTop {n} words/phrases -> POSITIVE:")
    for i in reversed(top_pos_idx):
        print(f"  {feature_names[i]:25s} {coefs[i]:+.3f}")
    print(f"\nTop {n} words/phrases -> NEGATIVE:")
    for i in top_neg_idx:
        print(f"  {feature_names[i]:25s} {coefs[i]:+.3f}")


def plot_nn_training_history(history) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    path = SCREENSHOTS_DIR / "training_history.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def build_tfidf_pipeline() -> Pipeline:
    """
    NOTE: deliberately NOT using stop_words='english'. sklearn's default
    English stopword list includes "not", "no", "never" -- exactly the
    words that flip a sentence's sentiment. Stripping them would throw away
    the signal we most need. TF-IDF's own IDF weighting already suppresses
    truly uninformative common words (like "the", "a") without needing an
    explicit stopword list, and ngram_range=(1,2) lets bigrams like
    "not good" survive as a single feature instead of being lost as two
    separately-weak unigrams.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def build_nn_model(vectorizer: TextVectorization) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,), dtype=tf.string),
        vectorizer,
        tf.keras.layers.Embedding(input_dim=vectorizer.vocabulary_size(), output_dim=32, mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    args = parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    df = load_and_clean_data()
    plot_eda(df)

    # .to_numpy(dtype=object) instead of .values: pandas 3.x defaults string
    # columns to an Arrow-backed dtype, and sklearn's train_test_split
    # indexing doesn't handle that array type correctly -- forcing a plain
    # numpy object array of Python strings avoids the incompatibility.
    X = df["review"].to_numpy(dtype=object)
    y = (df["sentiment"] == "positive").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    print(f"\nTrain: {len(X_train)}  Test: {len(X_test)}")

    # ---------------- Model A: TF-IDF + Logistic Regression ----------------
    print("\n" + "=" * 60)
    print("MODEL A: TF-IDF + Logistic Regression")
    print("=" * 60)
    tfidf_pipeline = build_tfidf_pipeline()
    tfidf_pipeline.fit(X_train, y_train)

    tfidf_pred = tfidf_pipeline.predict(X_test)
    tfidf_proba = tfidf_pipeline.predict_proba(X_test)[:, 1]
    tfidf_metrics = evaluate_binary(y_test, tfidf_pred, tfidf_proba)
    print(f"Vocabulary size: {len(tfidf_pipeline.named_steps['tfidf'].vocabulary_)}")
    for k, v in tfidf_metrics.items():
        print(f"  {k}: {v:.4f}")

    plot_top_tfidf_words(tfidf_pipeline)
    joblib.dump(tfidf_pipeline, TFIDF_MODEL_PATH)
    print(f"Saved {TFIDF_MODEL_PATH}")

    # ---------------- Model B: Embedding + Dense (Keras) ----------------
    print("\n" + "=" * 60)
    print("MODEL B: Embedding + GlobalAveragePooling + Dense (Keras)")
    print("=" * 60)

    # Unlike sklearn's random_state, Keras training isn't deterministic by
    # default (weight init, batch shuffling, dropout all draw from global
    # random state) -- seeding explicitly here makes THIS model reproducible
    # too, matching the standard the rest of the portfolio already holds to.
    tf.keras.utils.set_random_seed(args.random_state)

    vectorizer = TextVectorization(max_tokens=20000, output_sequence_length=250)
    vectorizer.adapt(X_train)  # vocabulary fit on TRAINING data only -- same no-leakage rule as StandardScaler
    print(f"Vocabulary size: {vectorizer.vocabulary_size()}")

    nn_model = build_nn_model(vectorizer)
    nn_model.summary()

    X_train_arr = np.array(X_train, dtype=object)
    X_test_arr = np.array(X_test, dtype=object)

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    history = nn_model.fit(
        X_train_arr, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=256,
        callbacks=[early_stop],
        verbose=2,
    )
    plot_nn_training_history(history)

    nn_proba = nn_model.predict(X_test_arr, verbose=0).flatten()
    nn_pred = (nn_proba >= 0.5).astype(int)
    nn_metrics = evaluate_binary(y_test, nn_pred, nn_proba)
    print("\nTest set results:")
    for k, v in nn_metrics.items():
        print(f"  {k}: {v:.4f}")

    nn_model.save(NN_MODEL_PATH)
    print(f"Saved {NN_MODEL_PATH}")

    # ---------------- Comparison ----------------
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (test set)")
    print("=" * 60)
    print(f"{'Metric':12s} {'TF-IDF+LogReg':>15s} {'Embedding NN':>15s}")
    for k in tfidf_metrics:
        print(f"{k:12s} {tfidf_metrics[k]:>15.4f} {nn_metrics[k]:>15.4f}")

    plot_roc_curves({
        "TF-IDF + LogReg": (y_test, tfidf_proba),
        "Embedding NN": (y_test, nn_proba),
    })
    plot_confusion_matrices({
        "TF-IDF + LogReg": (y_test, tfidf_pred),
        "Embedding NN": (y_test, nn_pred),
    })

    metrics_out = {
        "tfidf_logreg": tfidf_metrics,
        "embedding_nn": nn_metrics,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "vocab_size_tfidf": len(tfidf_pipeline.named_steps["tfidf"].vocabulary_),
        "vocab_size_nn": int(vectorizer.vocabulary_size()),
        "epochs_trained": len(history.history["loss"]),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nSaved {METRICS_PATH}")
    print("\nDone. Run 'streamlit run app.py' next.")


if __name__ == "__main__":
    main()
