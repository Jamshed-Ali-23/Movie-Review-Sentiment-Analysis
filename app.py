"""
app.py - IMDB Sentiment Analyzer (Streamlit UI)
================================================
Run:  streamlit run app.py
"""

import os
import re
import time
import joblib
import numpy as np
import nltk
import streamlit as st
from nltk.corpus import stopwords

# --- Page Config --------------------------------------------------------------
st.set_page_config(
    page_title="Sentiment Analyzer | IMDB Reviews",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- NLTK ---------------------------------------------------------------------
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

# --- Paths --------------------------------------------------------------------
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# --- Clean CSS ----------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #1e1e2f;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] span {
    color: #d0d0e0 !important;
}

/* Text area - ensure typed text is clearly visible */
.stTextArea textarea {
    background-color: #ffffff !important;
    color: #111111 !important;
    border: 2px solid #d0d0d0 !important;
    border-radius: 8px !important;
    font-size: 1rem !important;
    line-height: 1.6 !important;
    padding: 12px !important;
}
.stTextArea textarea:focus {
    border-color: #667eea !important;
    box-shadow: 0 0 0 2px rgba(102,126,234,0.25) !important;
}
.stTextArea textarea::placeholder {
    color: #999999 !important;
}

/* Buttons */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.5rem !important;
    transition: all 0.2s !important;
}

/* Positive result card */
.result-pos {
    background: linear-gradient(135deg, #d4edda, #c3e6cb);
    border: 2px solid #28a745;
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
}
.result-pos h2 { color: #155724; margin: 0.3rem 0; }
.result-pos p  { color: #1e7e34; margin: 0; }

/* Negative result card */
.result-neg {
    background: linear-gradient(135deg, #f8d7da, #f5c6cb);
    border: 2px solid #dc3545;
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
}
.result-neg h2 { color: #721c24; margin: 0.3rem 0; }
.result-neg p  { color: #bd2130; margin: 0; }

/* Comparison table */
.cmp-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 0.5rem;
}
.cmp-table th {
    background: #667eea;
    color: white;
    padding: 10px 14px;
    text-align: left;
    font-size: 0.9rem;
}
.cmp-table td {
    padding: 10px 14px;
    border-bottom: 1px solid #e0e0e0;
    font-size: 0.9rem;
    color: #333;
}
.cmp-table tr:nth-child(even) td {
    background: #f9f9fb;
}
.cmp-winner {
    font-weight: 700;
    color: #28a745;
}
</style>
""", unsafe_allow_html=True)


# --- Model Loader -------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    vec_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    nb_path  = os.path.join(MODEL_DIR, "naive_bayes_model.pkl")
    lr_path  = os.path.join(MODEL_DIR, "logistic_regression.pkl")

    missing = [p for p in [vec_path, nb_path, lr_path] if not os.path.exists(p)]
    if missing:
        return None, None, None, missing

    vectorizer = joblib.load(vec_path)
    nb_model   = joblib.load(nb_path)
    lr_model   = joblib.load(lr_path)
    return vectorizer, nb_model, lr_model, []


# --- Text Cleaner -------------------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.lower()
    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


# --- Predict ------------------------------------------------------------------
def predict_sentiment(text, vectorizer, model):
    cleaned  = clean_text(text)
    features = vectorizer.transform([cleaned])
    pred     = model.predict(features)[0]
    proba    = model.predict_proba(features)[0]
    return pred, proba, cleaned


# ==============================================================================
#  SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("## 🎬 Sentiment Analyzer")
    st.markdown("---")

    mode = st.radio(
        "Analysis Mode",
        ["Single Model", "Compare Models"],
        help="Single Model: pick one model. Compare: run both side-by-side."
    )

    if mode == "Single Model":
        model_choice = st.selectbox(
            "Choose Model",
            ["Logistic Regression", "Multinomial Naive Bayes"],
        )
    else:
        model_choice = None  # both

    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    Classifies movie reviews as **Positive** or **Negative** using ML models
    trained on the **IMDB 50K** dataset.

    **Pipeline:**
    - HTML & punctuation removal
    - NLTK stopword filtering
    - TF-IDF vectorization (50K features)
    - GridSearchCV hyperparameter tuning
    """)

    st.markdown("---")
    st.markdown("### Model Details")
    st.markdown("""
    | | Naive Bayes | Logistic Reg. |
    |---|---|---|
    | **Accuracy** | ~88.5% | ~90.6% |
    | **Tuned Param** | alpha | C |
    | **Best Value** | 1.0 | 5.0 |
    """)

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; font-size:0.75rem; color:#888;'>"
        "Built with Scikit-learn + NLTK + Streamlit</p>",
        unsafe_allow_html=True
    )


# ==============================================================================
#  MAIN
# ==============================================================================

# Header
st.markdown("# 🎬 IMDB Sentiment Analyzer")
st.markdown("Classify any movie review as **Positive** or **Negative** in real-time.")
st.markdown("---")

# Load models
with st.spinner("Loading models..."):
    vectorizer, nb_model, lr_model, missing = load_models()

if missing:
    st.error(
        "**Model files not found.** Run training first:\n\n"
        "```bash\npython train_model.py\n```\n\n"
        "Missing:\n" + "\n".join(f"- `{os.path.basename(p)}`" for p in missing)
    )
    st.stop()

# --- Sample Button Callbacks (must be defined BEFORE the widget) ---------------
POSITIVE_SAMPLE = (
    "This movie was an absolute masterpiece! The storytelling was brilliant, "
    "the cinematography was breathtaking, and the performances were Oscar-worthy. "
    "I was completely captivated from the opening scene to the final credits. "
    "Highly recommend to anyone who loves great cinema!"
)
NEGATIVE_SAMPLE = (
    "What a complete waste of time and money. The plot made absolutely no sense, "
    "the acting was wooden and unconvincing, and the special effects looked like "
    "they were done on a budget of ten dollars. I walked out halfway through "
    "and I regret even starting it. Avoid at all costs."
)

def _set_positive():
    st.session_state["review_input"] = POSITIVE_SAMPLE

def _set_negative():
    st.session_state["review_input"] = NEGATIVE_SAMPLE


# --- Input Section ------------------------------------------------------------
st.subheader("Enter Your Review")

# Quick sample buttons (callbacks fire before next rerun, so state is set before widget)
col_s1, col_s2, col_s3 = st.columns([1, 1, 3])
with col_s1:
    st.button("😊 Positive Sample", on_click=_set_positive)
with col_s2:
    st.button("😞 Negative Sample", on_click=_set_negative)

user_review = st.text_area(
    label="Type or paste a movie review below:",
    placeholder="Example: This film was an absolute masterpiece. The acting was superb and the storyline kept me hooked from start to finish!",
    height=180,
    key="review_input",
)

st.markdown("")  # spacer
analyze = st.button("🔍  Analyze Sentiment", type="primary", use_container_width=True)

st.markdown("---")

# --- Results ------------------------------------------------------------------
if analyze:
    if not user_review.strip():
        st.warning("Please enter a review before analyzing.")
    else:
        # ======================================================================
        #  SINGLE MODEL MODE
        # ======================================================================
        if mode == "Single Model":
            active_model = lr_model if model_choice == "Logistic Regression" else nb_model
            with st.spinner("Analyzing..."):
                time.sleep(0.3)
                pred, proba, cleaned = predict_sentiment(user_review, vectorizer, active_model)

            label      = "Positive" if pred == 1 else "Negative"
            emoji      = "😊" if pred == 1 else "😞"
            card_cls   = "result-pos" if pred == 1 else "result-neg"
            conf       = round(max(proba) * 100, 2)
            pos_pct    = round(proba[1] * 100, 2)
            neg_pct    = round(proba[0] * 100, 2)

            st.subheader(f"Result  —  {model_choice}")

            st.markdown(
                f'<div class="{card_cls}">'
                f'<div style="font-size:2.5rem;">{emoji}</div>'
                f'<h2>{label}</h2>'
                f'<p>Confidence: <strong>{conf}%</strong></p>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown("")
            c1, c2 = st.columns(2)
            c1.metric("Positive Probability", f"{pos_pct}%")
            c2.metric("Negative Probability", f"{neg_pct}%")

            st.progress(int(pos_pct), text=f"Positive: {pos_pct}%")
            st.progress(int(neg_pct), text=f"Negative: {neg_pct}%")

            with st.expander("View Preprocessed Text"):
                st.code(cleaned, language=None)

            st.caption(
                f"Model: {model_choice}  |  "
                f"Words: {len(user_review.split())}  |  "
                f"Tokens after cleaning: {len(cleaned.split())}"
            )

        # ======================================================================
        #  COMPARISON MODE
        # ======================================================================
        else:
            with st.spinner("Running both models..."):
                time.sleep(0.3)
                nb_pred, nb_proba, cleaned = predict_sentiment(user_review, vectorizer, nb_model)
                lr_pred, lr_proba, _       = predict_sentiment(user_review, vectorizer, lr_model)

            st.subheader("Model Comparison")

            col_nb, col_lr = st.columns(2)

            # --- Naive Bayes column ---
            with col_nb:
                nb_label = "Positive" if nb_pred == 1 else "Negative"
                nb_emoji = "😊" if nb_pred == 1 else "😞"
                nb_cls   = "result-pos" if nb_pred == 1 else "result-neg"
                nb_conf  = round(max(nb_proba) * 100, 2)

                st.markdown("#### Multinomial Naive Bayes")
                st.markdown(
                    f'<div class="{nb_cls}">'
                    f'<div style="font-size:2rem;">{nb_emoji}</div>'
                    f'<h2>{nb_label}</h2>'
                    f'<p>Confidence: <strong>{nb_conf}%</strong></p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.progress(int(round(nb_proba[1]*100)), text=f"Positive: {nb_proba[1]*100:.1f}%")
                st.progress(int(round(nb_proba[0]*100)), text=f"Negative: {nb_proba[0]*100:.1f}%")

            # --- Logistic Regression column ---
            with col_lr:
                lr_label = "Positive" if lr_pred == 1 else "Negative"
                lr_emoji = "😊" if lr_pred == 1 else "😞"
                lr_cls   = "result-pos" if lr_pred == 1 else "result-neg"
                lr_conf  = round(max(lr_proba) * 100, 2)

                st.markdown("#### Logistic Regression")
                st.markdown(
                    f'<div class="{lr_cls}">'
                    f'<div style="font-size:2rem;">{lr_emoji}</div>'
                    f'<h2>{lr_label}</h2>'
                    f'<p>Confidence: <strong>{lr_conf}%</strong></p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.progress(int(round(lr_proba[1]*100)), text=f"Positive: {lr_proba[1]*100:.1f}%")
                st.progress(int(round(lr_proba[0]*100)), text=f"Negative: {lr_proba[0]*100:.1f}%")

            # --- Comparison Table ---
            st.markdown("")
            st.markdown("#### Detailed Comparison")

            agree = "Yes ✅" if nb_label == lr_label else "No ❌"
            nb_pos = f"{nb_proba[1]*100:.2f}%"
            lr_pos = f"{lr_proba[1]*100:.2f}%"
            nb_neg = f"{nb_proba[0]*100:.2f}%"
            lr_neg = f"{lr_proba[0]*100:.2f}%"
            winner = "Logistic Regression" if lr_conf >= nb_conf else "Naive Bayes"

            st.markdown(f"""
<table class="cmp-table">
<tr><th>Metric</th><th>Naive Bayes</th><th>Logistic Regression</th></tr>
<tr><td>Prediction</td><td>{nb_label}</td><td>{lr_label}</td></tr>
<tr><td>Confidence</td><td>{nb_conf}%</td><td>{lr_conf}%</td></tr>
<tr><td>Positive Prob.</td><td>{nb_pos}</td><td>{lr_pos}</td></tr>
<tr><td>Negative Prob.</td><td>{nb_neg}</td><td>{lr_neg}</td></tr>
<tr><td>Models Agree?</td><td colspan="2" style="text-align:center;">{agree}</td></tr>
<tr><td>More Confident</td><td colspan="2" style="text-align:center;" class="cmp-winner">{winner} ({max(nb_conf, lr_conf)}%)</td></tr>
</table>
""", unsafe_allow_html=True)

            with st.expander("View Preprocessed Text"):
                st.code(cleaned, language=None)

            st.caption(
                f"Words: {len(user_review.split())}  |  "
                f"Tokens after cleaning: {len(cleaned.split())}"
            )

# --- Footer -------------------------------------------------------------------
st.markdown("")
st.markdown(
    "<div style='text-align:center; padding:1rem; color:#aaa; font-size:0.8rem;'>"
    "IMDB Sentiment Analyzer &middot; Trained on 50,000 Reviews &middot; "
    "Scikit-learn + NLTK + Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
