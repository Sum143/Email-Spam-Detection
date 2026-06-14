"""
train_model.py
--------------
Run this script once to generate (or regenerate) the model artifacts:
  • spam_model.pkl      – trained KNN classifier
  • bow_vectorizer.pkl  – fitted Bag-of-Words vectorizer

Usage:
    python train_model.py

Expects emails.csv in the same directory with columns:
    text  – raw email/SMS text
    spam  – label  (1 = spam, 0 = ham)
"""

import re
import pickle
import pandas as pd
import nltk

# Download NLTK resources
for r in ['stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(r, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv("emails.csv")
print(f"Dataset shape: {df.shape}")
print(df['spam'].value_counts().rename({0: 'Ham', 1: 'Spam'}))

# ── Preprocessing ─────────────────────────────────────────────────────────────
stop_words = set(stopwords.words("english"))
stemmer    = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess_text(text: str) -> str:
    text  = str(text).lower()
    text  = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [stemmer.stem(w) for w in words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(preprocess_text)

X = df["clean_text"]
y = df["spam"]

# ── Train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── Vectorisation ─────────────────────────────────────────────────────────────
bow = CountVectorizer(max_features=5000)
X_train_bow = bow.fit_transform(X_train)
X_test_bow  = bow.transform(X_test)

# ── Model training ────────────────────────────────────────────────────────────
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_bow, y_train)

# ── Evaluation ────────────────────────────────────────────────────────────────
y_pred   = knn.predict(X_test_bow)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy : {accuracy:.4f}")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

# ── Save artefacts ────────────────────────────────────────────────────────────
with open("spam_model.pkl", "wb") as f:
    pickle.dump(knn, f)

with open("bow_vectorizer.pkl", "wb") as f:
    pickle.dump(bow, f)

print("✅  Saved: spam_model.pkl  |  bow_vectorizer.pkl")
