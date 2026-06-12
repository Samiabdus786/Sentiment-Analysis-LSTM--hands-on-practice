import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import re
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Sentiment Analysis – LSTM", page_icon="💬", layout="wide")

st.title("💬 Sentiment Analysis using LSTM")
st.markdown(
    "Train an **LSTM-based sentiment classifier** on custom or built-in data. "
    "The model maps raw text → positive / negative / neutral."
)

st.sidebar.header("⚙️ Settings")
max_words  = st.sidebar.slider("Vocabulary Size",     500,  10000, 3000, step=500)
max_len    = st.sidebar.slider("Max Review Length",    20,    200,  80,  step=10)
embed_dim  = st.sidebar.slider("Embedding Dimension",  16,    128,  64,  step=16)
lstm_units = st.sidebar.slider("LSTM Units",           16,    128,  64,  step=16)
epochs     = st.sidebar.slider("Epochs",                5,     30,  10)

# ── Built-in sample dataset ──────────────────────────────────────────────────
SAMPLE_TEXTS = [
    ("I love this product, it's amazing!", 1),
    ("Absolutely fantastic experience, highly recommended.", 1),
    ("Great quality and fast delivery.", 1),
    ("The best purchase I have ever made!", 1),
    ("Very happy with this item.", 1),
    ("This is wonderful and exceeded expectations.", 1),
    ("Superb! Works perfectly.", 1),
    ("Outstanding service and quality.", 1),
    ("Loved every bit of it.", 1),
    ("Brilliant! Five stars.", 1),
    ("Terrible product, complete waste of money.", 0),
    ("Very disappointed, would not recommend.", 0),
    ("Broke after one day, very poor quality.", 0),
    ("Awful experience, never buying again.", 0),
    ("The worst thing I've ever bought.", 0),
    ("Horrible, does not work at all.", 0),
    ("Do not buy this, it's a scam.", 0),
    ("Dreadful quality and terrible support.", 0),
    ("Completely useless product.", 0),
    ("Waste of time and money.", 0),
    ("It's okay, nothing special.", 0),
    ("Average product, meets basic needs.", 1),
    ("Decent but not worth the price.", 0),
    ("Works as described, nothing more.", 1),
    ("Not bad, but could be better.", 0),
    ("Mediocre at best.", 0),
    ("It does the job, I suppose.", 1),
    ("Pretty good for the price.", 1),
    ("Satisfied with the purchase.", 1),
    ("A solid product overall.", 1),
]

def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.strip()

# ── Data upload or use samples ───────────────────────────────────────────────
st.subheader("📂 Dataset")
use_sample = st.checkbox("Use built-in sample dataset", value=True)
uploaded   = None
if not use_sample:
    uploaded = st.file_uploader("Upload CSV with columns: text, label (0=neg, 1=pos)", type=["csv"])

import pandas as pd
if use_sample:
    df = pd.DataFrame(SAMPLE_TEXTS, columns=["text", "label"])
    st.success(f"Using built-in dataset: **{len(df)} reviews**")
    st.dataframe(df, use_container_width=True)
elif uploaded:
    df = pd.read_csv(uploaded)
    st.success(f"Loaded {len(df)} rows.")
    st.dataframe(df.head())
else:
    st.info("Upload a CSV file or check 'Use built-in sample dataset'.")
    df = None

if df is not None and st.button("🚀 Train Sentiment LSTM"):
    texts  = df["text"].apply(clean).tolist()
    labels = df["label"].values

    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    seqs   = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")

    split  = int(len(padded) * 0.8)
    X_tr, X_te = padded[:split], padded[split:]
    y_tr, y_te = labels[:split], labels[split:]

    with st.spinner("Training …"):
        model = keras.Sequential([
            layers.Embedding(max_words, embed_dim, input_length=max_len),
            layers.SpatialDropout1D(0.2),
            layers.LSTM(lstm_units, dropout=0.2, recurrent_dropout=0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(1,  activation="sigmoid"),
        ])
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        history = model.fit(X_tr, y_tr, epochs=epochs,
                            batch_size=8, validation_split=0.1, verbose=0)

    if len(X_te) > 0:
        loss, acc = model.evaluate(X_te, y_te, verbose=0)
        st.success(f"✅ Test Accuracy: **{acc*100:.2f}%**")
    else:
        st.info("Not enough data for test evaluation.")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        ax.plot(history.history["accuracy"],     label="Train")
        ax.plot(history.history.get("val_accuracy",[]), label="Val")
        ax.set_title("Accuracy"); ax.legend(); st.pyplot(fig)
    with col2:
        fig2, ax2 = plt.subplots()
        ax2.plot(history.history["loss"],     label="Train")
        ax2.plot(history.history.get("val_loss",[]),  label="Val")
        ax2.set_title("Loss"); ax2.legend(); st.pyplot(fig2)

    st.session_state["sent_model"]     = model
    st.session_state["sent_tokenizer"] = tokenizer

# ── Live sentiment prediction ────────────────────────────────────────────────
st.subheader("🔮 Analyze Your Review")
user_review = st.text_area("Enter any text:", "I absolutely loved this product!")
if st.button("Analyze"):
    if "sent_model" not in st.session_state:
        st.warning("Train the model first.")
    else:
        tok    = st.session_state["sent_tokenizer"]
        seq    = tok.texts_to_sequences([clean(user_review)])
        padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
        prob   = st.session_state["sent_model"].predict(padded, verbose=0)[0][0]

        if prob > 0.6:
            label, color = "😊 Positive", "#2ecc71"
        elif prob < 0.4:
            label, color = "😞 Negative", "#e74c3c"
        else:
            label, color = "😐 Neutral", "#f39c12"

        st.markdown(f"<h2 style='color:{color}'>{label}</h2>", unsafe_allow_html=True)
        st.progress(float(prob))
        st.write(f"Confidence score: **{prob:.3f}** (>0.5 = Positive)")

st.markdown("---")
st.markdown("**Architecture:** Embedding → SpatialDropout → LSTM → Dense → Sigmoid")
