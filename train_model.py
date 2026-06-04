"""
Sentiment Analyzer - Model Training Pipeline
============================================
Trains Multinomial Naive Bayes and Logistic Regression models
on the IMDB 50K Movie Reviews dataset.

Run this script ONCE before launching the Streamlit app:
    python train_model.py
"""

import os
import re
import sys
import time
import warnings
import pandas as pd
import numpy as np
import joblib
import nltk
import seaborn as sns
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no GUI popup)
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# --- NLTK Resources ----------------------------------------------------------
print("=" * 65)
print("  IMDB Sentiment Analyzer - Training Pipeline")
print("=" * 65)
print("\n[1/6] Downloading NLTK resources...")
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

# --- Paths --------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "IMDB Dataset.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# --- 1. Load Dataset ---------------------------------------------------------
print(f"\n[2/6] Loading dataset from: {DATA_PATH}")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\n[ERROR] Dataset not found at:\n    {DATA_PATH}\n\n"
        "Please download 'IMDB Dataset.csv' from:\n"
        "  https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews\n"
        "and place it inside the 'data/' folder.\n"
    )

df = pd.read_csv(DATA_PATH)
print(f"   [OK] Loaded {len(df):,} rows  |  Columns: {list(df.columns)}")

# --- 2. Basic EDA ------------------------------------------------------------
print("\n[3/6] Data Quality Check & Preprocessing...")
print(f"   Before dedup  : {len(df):,} rows")
df.drop_duplicates(inplace=True)
df.dropna(subset=["review", "sentiment"], inplace=True)
print(f"   After dedup   : {len(df):,} rows")
print(f"   Class balance :\n{df['sentiment'].value_counts().to_string()}")


# --- 3. Text Preprocessing ---------------------------------------------------
def clean_text(text: str) -> str:
    """
    Pipeline:
      1. Remove HTML tags / entities
      2. Strip non-alpha characters
      3. Lowercase
      4. Remove stopwords
    """
    text = re.sub(r"<[^>]+>", " ", text)           # remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", " ", text)       # keep only letters
    text = text.lower()
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


print("   Cleaning text (this may take ~60s on 50K reviews)...")
t0 = time.time()
df["clean_review"] = df["review"].apply(clean_text)
print(f"   [OK] Cleaning done in {time.time() - t0:.1f}s")

# Encode labels
df["label"] = (df["sentiment"] == "positive").astype(int)

# --- 4. Train / Test Split ----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_review"], df["label"],
    test_size=0.20, random_state=42, stratify=df["label"]
)
print(f"\n   Train size : {len(X_train):,}  |  Test size : {len(X_test):,}")

# --- 5. TF-IDF Vectorization -------------------------------------------------
print("\n[4/6] Fitting TF-IDF Vectorizer...")
tfidf = TfidfVectorizer(
    max_features=50_000,
    ngram_range=(1, 2),   # unigrams + bigrams
    sublinear_tf=True,
    min_df=3,
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
print(f"   [OK] Vocabulary size : {len(tfidf.vocabulary_):,} features")

# Save vectorizer
vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
joblib.dump(tfidf, vec_path)
print(f"   [OK] Vectorizer saved -> {vec_path}")

# --- 6a. Multinomial Naive Bayes ----------------------------------------------
print("\n[5/6] Training Models with GridSearchCV...")
print("\n   -- Multinomial Naive Bayes --")
nb_params  = {"alpha": [0.1, 0.5, 1.0, 2.0]}
nb_grid    = GridSearchCV(MultinomialNB(), nb_params, cv=5,
                          scoring="f1", n_jobs=-1, verbose=0)
nb_grid.fit(X_train_tfidf, y_train)
nb_best    = nb_grid.best_estimator_
nb_preds   = nb_best.predict(X_test_tfidf)
nb_acc     = accuracy_score(y_test, nb_preds)
print(f"   Best alpha   : {nb_grid.best_params_['alpha']}")
print(f"   Test Accuracy: {nb_acc:.4f}")

print("\n   Classification Report - Naive Bayes:\n")
print(classification_report(y_test, nb_preds,
                             target_names=["Negative", "Positive"]))

nb_path = os.path.join(MODEL_DIR, "naive_bayes_model.pkl")
joblib.dump(nb_best, nb_path)
print(f"   [OK] NB model saved -> {nb_path}")

# --- 6b. Logistic Regression -------------------------------------------------
print("\n   -- Logistic Regression --")
lr_params = {"C": [0.1, 1.0, 5.0, 10.0]}
lr_grid   = GridSearchCV(
    LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42),
    lr_params, cv=5, scoring="f1", n_jobs=-1, verbose=0,
)
lr_grid.fit(X_train_tfidf, y_train)
lr_best   = lr_grid.best_estimator_
lr_preds  = lr_best.predict(X_test_tfidf)
lr_acc    = accuracy_score(y_test, lr_preds)
print(f"   Best C       : {lr_grid.best_params_['C']}")
print(f"   Test Accuracy: {lr_acc:.4f}")

print("\n   Classification Report - Logistic Regression:\n")
print(classification_report(y_test, lr_preds,
                             target_names=["Negative", "Positive"]))

lr_path = os.path.join(MODEL_DIR, "logistic_regression.pkl")
joblib.dump(lr_best, lr_path)
print(f"   [OK] LR model saved -> {lr_path}")

# --- 7. Confusion Matrix Plots -----------------------------------------------
print("\n[6/6] Generating Confusion Matrix Heatmaps...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Confusion Matrices - IMDB Sentiment Analysis", fontsize=15, fontweight="bold")

for ax, preds, title in zip(
    axes,
    [nb_preds, lr_preds],
    ["Multinomial Naive Bayes", "Logistic Regression"],
):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax, linewidths=0.5,
    )
    acc = accuracy_score(y_test, preds)
    ax.set_title(f"{title}\nAccuracy: {acc:.4f}", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)

plt.tight_layout()
cm_path = os.path.join(MODEL_DIR, "confusion_matrices.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
print(f"   [OK] Confusion matrices saved -> {cm_path}")

# --- Summary -----------------------------------------------------------------
print("\n" + "=" * 65)
print("  [DONE] Training Complete!")
print("=" * 65)
print(f"  Naive Bayes Accuracy    : {nb_acc:.4f}  ({nb_acc*100:.2f}%)")
print(f"  Logistic Regression Acc : {lr_acc:.4f}  ({lr_acc*100:.2f}%)")
print(f"\n  Saved models in: {MODEL_DIR}")
print("\n  >> Now run the Streamlit app:")
print("     streamlit run app.py\n")
