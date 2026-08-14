"""
app.py
------
PROJECT 4: IMDb Sentiment Analysis

STREAMLIT APPLICATION ONLY. Loads both already-trained models from disk
and lets the user compare them side by side on the same input.

Run:
    streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

from text_preprocessing import clean_text

st.set_page_config(page_title="Movie Review Sentiment Analyzer", page_icon="🎬", layout="centered")

TFIDF_MODEL_PATH = "models/tfidf_logreg.joblib"
NN_MODEL_PATH = "models/embedding_nn.keras"
METRICS_PATH = "metrics.json"

EXAMPLE_REVIEWS = {
    "Glowing review": (
        "This film was an absolute masterpiece. The performances were "
        "brilliant, the direction was flawless, and I was moved to tears "
        "by the ending. Easily one of the best movies I've seen in years."
    ),
    "Scathing review": (
        "This was one of the worst movies I have ever sat through. The "
        "acting was wooden, the plot made no sense, and I wanted to walk "
        "out after twenty minutes. A complete waste of time."
    ),
    "Mixed review": (
        "The visuals were stunning and the soundtrack was great, but the "
        "pacing dragged in the middle and the dialogue felt clunky at "
        "times. Not bad, but not great either."
    ),
}


@st.cache_resource
def load_tfidf_model():
    if not os.path.exists(TFIDF_MODEL_PATH):
        st.error(f"{TFIDF_MODEL_PATH} not found. Run `python train.py` first.")
        st.stop()
    return joblib.load(TFIDF_MODEL_PATH)


@st.cache_resource
def load_nn_model():
    if not os.path.exists(NN_MODEL_PATH):
        st.error(f"{NN_MODEL_PATH} not found. Run `python train.py` first.")
        st.stop()
    return tf.keras.models.load_model(NN_MODEL_PATH)


@st.cache_resource
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def explain_tfidf_prediction(pipeline, text: str, top_n: int = 8):
    """
    Exact decomposition, not an approximation: a linear model's score is
    literally the sum of (feature value x coefficient) across every
    feature. This just sorts that sum by term, for terms actually present
    in this specific piece of text.
    """
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    X_vec = tfidf.transform([text])
    feature_names = np.array(tfidf.get_feature_names_out())

    nonzero_idx = X_vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return [], []

    contributions = np.asarray(X_vec[0, nonzero_idx].todense()).flatten() * clf.coef_[0][nonzero_idx]
    words = feature_names[nonzero_idx]
    order = np.argsort(contributions)

    top_negative = [(words[i], float(contributions[i])) for i in order[:top_n] if contributions[i] < 0]
    top_positive = [(words[i], float(contributions[i])) for i in order[::-1][:top_n] if contributions[i] > 0]
    return top_positive, top_negative


tfidf_pipeline = load_tfidf_model()
nn_model = load_nn_model()
metrics = load_metrics()

st.title("🎬 Movie Review Sentiment Analyzer")
st.write(
    "Paste a movie review and compare predictions from two different text "
    "representations: classical TF-IDF + Logistic Regression, and a neural "
    "embedding model."
)

if metrics:
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "TF-IDF + LogReg accuracy", f"{metrics['tfidf_logreg']['accuracy']:.1%}",
            help=f"ROC-AUC: {metrics['tfidf_logreg']['roc_auc']:.3f}",
        )
    with col2:
        st.metric(
            "Embedding NN accuracy", f"{metrics['embedding_nn']['accuracy']:.1%}",
            help=f"ROC-AUC: {metrics['embedding_nn']['roc_auc']:.3f}",
        )

st.subheader("Try an example")
if "review_text" not in st.session_state:
    st.session_state.review_text = ""
example_cols = st.columns(3)
for col, (label, text) in zip(example_cols, EXAMPLE_REVIEWS.items()):
    if col.button(label, use_container_width=True):
        st.session_state.review_text = text

st.text_area("Movie review", key="review_text", height=180, placeholder="Paste or write a movie review here...")

model_choice = st.radio(
    "Model to use", ["TF-IDF + Logistic Regression", "Embedding Neural Network"], horizontal=True
)

predict_clicked = st.button("🔍 Analyze Sentiment", type="primary")

if predict_clicked:
    if not st.session_state.review_text.strip():
        st.warning("Type or paste a review first.")
    else:
        cleaned = clean_text(st.session_state.review_text)

        if model_choice == "TF-IDF + Logistic Regression":
            proba = tfidf_pipeline.predict_proba([cleaned])[0]
        else:
            proba_pos = float(nn_model.predict(np.array([cleaned], dtype=object), verbose=0)[0][0])
            proba = np.array([1 - proba_pos, proba_pos])

        pred_positive = proba[1] >= 0.5
        confidence = proba[1] if pred_positive else proba[0]

        if pred_positive:
            st.success(f"### 😊 Positive ({confidence:.1%} confidence)")
        else:
            st.error(f"### 😞 Negative ({confidence:.1%} confidence)")

        st.progress(float(proba[1]), text=f"P(positive) = {proba[1]:.1%}")

        if model_choice == "TF-IDF + Logistic Regression":
            top_pos, top_neg = explain_tfidf_prediction(tfidf_pipeline, cleaned)
            if top_pos or top_neg:
                st.subheader("What drove this prediction")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Pushed toward POSITIVE**")
                    for word, val in top_pos:
                        st.write(f"`{word}` (+{val:.2f})")
                with col_b:
                    st.markdown("**Pushed toward NEGATIVE**")
                    for word, val in top_neg:
                        st.write(f"`{word}` ({val:.2f})")
                st.caption(
                    "This is exact, not approximated: a linear model's score IS the "
                    "sum of (each word's TF-IDF value x its learned coefficient). "
                    "This shows exactly which words in THIS review moved the score, "
                    "and by how much."
                )
        else:
            st.caption(
                "The embedding model averages learned word vectors, so individual "
                "per-word contributions aren't as directly decomposable as they are "
                "for the linear TF-IDF model above -- one real trade-off between the "
                "two approaches: interpretability vs. a potentially richer "
                "representation."
            )

st.divider()
st.caption(
    "Both models trained on the IMDb 50K movie review dataset. TF-IDF + "
    "Logistic Regression: sparse, count-based, fully interpretable. "
    "Embedding NN: dense, learned representations via Keras."
)
