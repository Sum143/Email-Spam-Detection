import streamlit as st
import pickle
import re
import nltk
import os

# Download NLTK resources silently
for resource in ['stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(resource, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered",
)

# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model_path = os.path.join(os.path.dirname(__file__), "spam_model.pkl")
    vec_path   = os.path.join(os.path.dirname(__file__), "bow_vectorizer.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_artifacts()

# ── Preprocessing ─────────────────────────────────────────────────────────────
stop_words  = set(stopwords.words("english"))
stemmer     = PorterStemmer()
lemmatizer  = WordNetLemmatizer()

def preprocess_text(text: str) -> str:
    text  = str(text).lower()
    text  = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [stemmer.stem(w) for w in words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📧 Email Spam Detector")
st.markdown(
    "Paste an email or SMS message below and click **Predict** to find out "
    "whether it's **Spam** or **Ham (Not Spam)**."
)
st.divider()

# Sample buttons
col1, col2 = st.columns(2)
with col1:
    if st.button("📌 Load Spam Sample"):
        st.session_state["email_input"] = (
            "Congratulations! You have won a FREE iPhone. "
            "Click the link below to claim your prize now!"
        )
with col2:
    if st.button("📌 Load Ham Sample"):
        st.session_state["email_input"] = (
            "Hey, are you free for lunch tomorrow? "
            "Let me know and we can decide the place."
        )

# Text area
email_text = st.text_area(
    "✉️ Enter your email / message:",
    value=st.session_state.get("email_input", ""),
    height=180,
    placeholder="Type or paste your email text here...",
    key="email_input",
)

# Predict button
if st.button("🔍 Predict", type="primary", use_container_width=True):
    if not email_text.strip():
        st.warning("⚠️ Please enter some text before predicting.")
    else:
        clean   = preprocess_text(email_text)
        vec     = vectorizer.transform([clean])
        pred    = model.predict(vec)[0]
        proba   = model.predict_proba(vec)[0] if hasattr(model, "predict_proba") else None

        st.divider()
        if pred == 1:
            st.error("🚨 **SPAM** — This message looks like spam!", icon="🚫")
        else:
            st.success("✅ **HAM** — This message looks legitimate!", icon="📬")

        # Show probability if available
        if proba is not None:
            ham_pct  = proba[0] * 100
            spam_pct = proba[1] * 100
            c1, c2 = st.columns(2)
            c1.metric("Ham Confidence",  f"{ham_pct:.1f}%")
            c2.metric("Spam Confidence", f"{spam_pct:.1f}%")
            st.progress(int(spam_pct), text=f"Spam probability: {spam_pct:.1f}%")

        with st.expander("🔬 Preprocessed text"):
            st.code(clean if clean.strip() else "(empty after preprocessing)", language="text")

st.divider()
st.caption("Model: K-Nearest Neighbours (k=5) · Vectorizer: Bag of Words (5 000 features) · Dataset: SMS Spam Collection")
