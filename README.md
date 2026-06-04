# 🎬 IMDB Sentiment Analyzer

An interactive web application that classifies movie reviews as **Positive** or **Negative** using machine learning — built with **Scikit-learn**, **NLTK**, and **Streamlit**.

---

## 📁 Project Structure

```
sentiment-analyzer-app/
│
├── data/
│   └── IMDB Dataset.csv          ← Download from Kaggle (see below)
│
├── models/                        ← Auto-generated after training
│   ├── tfidf_vectorizer.pkl
│   ├── naive_bayes_model.pkl
│   ├── logistic_regression.pkl
│   └── confusion_matrices.png
│
├── notebooks/
│   └── model_training.ipynb      ← EDA + training notebook
│
├── app.py                         ← Streamlit UI
├── train_model.py                 ← Training pipeline script
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### Step 1 — Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Download the Dataset

1. Go to: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
2. Download **`IMDB Dataset.csv`**
3. Place it inside the **`data/`** folder:
   ```
   sentiment-analyzer-app/data/IMDB Dataset.csv
   ```

### Step 4 — Train the Models

```bash
python train_model.py
```

This will:
- Clean and preprocess all 50,000 reviews
- Fit a TF-IDF vectorizer (50K features, unigrams + bigrams)
- Run GridSearchCV for Naive Bayes (`alpha`) and Logistic Regression (`C`)
- Print full classification reports
- Save `.pkl` model files to `models/`
- Generate & save confusion matrix heatmaps

> ⏱ Training takes **3–8 minutes** depending on your hardware.

### Step 5 — Launch the Streamlit App

```bash
streamlit run app.py
```

Then open your browser at: **http://localhost:8501**

---

## 🚀 Features

| Feature | Description |
|---|---|
| **Model Selector** | Switch between Logistic Regression & Naive Bayes in real-time |
| **Review Input** | Paste any custom movie/product review |
| **Prediction Card** | Color-coded result (🟢 Positive / 🔴 Negative) |
| **Confidence Bars** | Progress bars showing exact probability per class |
| **Sample Reviews** | One-click positive/negative sample buttons |
| **Preprocessed View** | Inspect the cleaned token representation |

---

## 🤖 Models & Performance

| Model | Accuracy | Notes |
|---|---|---|
| Logistic Regression | ~89–91% | Best overall performance on sparse TF-IDF |
| Multinomial Naive Bayes | ~85–88% | Faster, great baseline |

---

## 🔬 NLP Pipeline

1. **HTML Removal** — strips `<br />`, tags, etc. via regex
2. **Punctuation / Symbol Strip** — keeps only alphabetic characters
3. **Lowercasing** — normalizes case
4. **Stopword Removal** — NLTK English stopword list
5. **TF-IDF Vectorization** — 50,000 features, 1-gram + 2-gram, sublinear TF scaling

---

## 📊 Hyperparameter Tuning (GridSearchCV)

| Model | Parameter | Values Tried |
|---|---|---|
| Logistic Regression | `C` (regularization) | 0.1, 1.0, 5.0, 10.0 |
| Multinomial Naive Bayes | `alpha` (smoothing) | 0.1, 0.5, 1.0, 2.0 |
| TF-IDF | `ngram_range` | (1,1), (1,2) |

---

## 🛠 Tech Stack

- **Python 3.x**
- **Scikit-learn** — ML models, TF-IDF, GridSearchCV
- **NLTK** — Stopword filtering
- **Pandas / NumPy** — Data manipulation
- **Joblib** — Model serialization
- **Seaborn / Matplotlib** — Confusion matrix visualization
- **Streamlit** — Interactive web UI

---

## 📄 License

This project is for educational purposes. The IMDB dataset is publicly available via Kaggle under open access terms.
