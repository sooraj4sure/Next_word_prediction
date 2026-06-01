import streamlit as st
import numpy as np
import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🔮",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #0d0d0f;
    --surface:   #161619;
    --border:    #2a2a30;
    --accent:    #7c6aff;
    --accent2:   #ff6a9e;
    --text:      #e8e8f0;
    --muted:     #6b6b80;
    --success:   #4fffb0;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; max-width: 780px !important; }

/* ── Hero banner ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--accent);
    border: 1px solid var(--accent);
    padding: 0.25rem 0.75rem;
    border-radius: 2px;
    margin-bottom: 1rem;
}
.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    line-height: 1.1;
    background: linear-gradient(135deg, var(--text) 30%, var(--accent) 70%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem;
}
.hero p {
    color: var(--muted);
    font-size: 1rem;
    margin: 0;
}

/* ── Card ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.25rem;
}
.card-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.6rem;
}

/* ── Text area override ── */
textarea {
    background: #0d0d0f !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 1rem !important;
    resize: vertical !important;
    caret-color: var(--accent) !important;
    transition: border-color 0.2s !important;
}
textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,106,255,0.15) !important;
    outline: none !important;
}

/* ── Slider override ── */
.stSlider > div { padding: 0 !important; }
.stSlider [data-baseweb="slider"] { margin-top: 0.5rem; }

/* ── Button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.75rem !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.15s !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Prediction chips ── */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 0.75rem;
}
.chip {
    background: rgba(124,106,255,0.12);
    border: 1px solid rgba(124,106,255,0.35);
    color: var(--accent);
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    padding: 0.45rem 1rem;
    border-radius: 100px;
    cursor: pointer;
    transition: background 0.2s, border-color 0.2s;
}
.chip:hover {
    background: rgba(124,106,255,0.25);
    border-color: var(--accent);
}

/* ── Result sentence box ── */
.result-box {
    background: #0d0d0f;
    border: 1px solid var(--border);
    border-left: 3px solid var(--success);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.95rem;
    line-height: 1.7;
    margin-top: 0.75rem;
    word-break: break-word;
}
.result-box .highlight {
    color: var(--success);
    font-weight: 700;
}

/* ── Divider ── */
hr.custom { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }

/* ── Error / info ── */
.stAlert { border-radius: 8px !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] { background: var(--surface) !important; }
</style>
""", unsafe_allow_html=True)


# ── Load model & tokenizer ─────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    errors = []
    for f in ["tokenizer.pkl", "lstm_model.h5", "max_len.pkl"]:
        if not os.path.exists(f):
            errors.append(f)
    if errors:
        return None, None, None, errors

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)
    model = load_model("lstm_model.h5")
    return tokenizer, model, max_len, []


# ── Prediction helper ─────────────────────────────────────────────────────
def predict_next_words(tokenizer, model, max_len, text: str, n: int = 5):
    """Return top-n predicted next words with their probabilities."""
    token_list = tokenizer.texts_to_sequences([text])[0]
    token_list = pad_sequences([token_list], maxlen=max_len - 1, padding="pre")
    probs = model.predict(token_list, verbose=0)[0]

    top_indices = np.argsort(probs)[::-1][:n]
    results = []
    for idx in top_indices:
        word = tokenizer.index_word.get(idx, "")
        if word:
            results.append((word, float(probs[idx])))
    return results


# ── Hero ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">LSTM · Deep Learning · NLP</div>
    <h1>Next Word<br>Predictor</h1>
    <p>Type a sentence and let the model suggest what comes next.</p>
</div>
""", unsafe_allow_html=True)

# ── Load artifacts ────────────────────────────────────────────────────────
with st.spinner("Loading model…"):
    tokenizer, model, max_len, missing = load_artifacts()

if missing:
    st.error(
        f"**Missing file(s):** `{'`, `'.join(missing)}`\n\n"
        "Place `tokenizer.pkl`, `lstm_model.h5`, and `max_len.pkl` "
        "in the same directory as `app.py`, then rerun."
    )
    st.stop()

# ── Input card ───────────────────────────────────────────────────────────
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="card-label">Your seed text</div>', unsafe_allow_html=True)

# Initialise session state
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "predictions" not in st.session_state:
    st.session_state.predictions = []
if "appended_word" not in st.session_state:
    st.session_state.appended_word = None

user_input = st.text_area(
    label="seed",
    value=st.session_state.input_text,
    placeholder="e.g.  The quick brown fox…",
    height=110,
    label_visibility="collapsed",
    key="seed_input",
)

col1, col2 = st.columns([2, 1])
with col2:
    num_words = st.slider("Top predictions", min_value=1, max_value=10, value=5)

with col1:
    predict_clicked = st.button("🔮  Predict next word", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)


# ── Run prediction ───────────────────────────────────────────────────────
if predict_clicked:
    text = user_input.strip()
    if not text:
        st.warning("Please enter some seed text first.")
    else:
        with st.spinner("Thinking…"):
            preds = predict_next_words(tokenizer, model, max_len, text, n=num_words)
        st.session_state.input_text = text
        st.session_state.predictions = preds


# ── Show predictions ──────────────────────────────────────────────────────
if st.session_state.predictions:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-label">Predicted next words</div>', unsafe_allow_html=True)

    # Probability bar chart
    words  = [p[0] for p in st.session_state.predictions]
    probs  = [round(p[1] * 100, 2) for p in st.session_state.predictions]

    import pandas as pd
    chart_df = pd.DataFrame({"Word": words, "Probability (%)": probs})
    st.bar_chart(chart_df.set_index("Word"), color="#7c6aff", use_container_width=True)

    # Clickable chips  ── appending a word re-runs predictions
    st.markdown('<div class="card-label" style="margin-top:1rem">Click a word to append it</div>', unsafe_allow_html=True)
    chips_html = '<div class="chip-row">'
    for w, p in st.session_state.predictions:
        chips_html += f'<span class="chip" title="{p*100:.2f}%">{w}</span>'
    chips_html += "</div>"
    st.markdown(chips_html, unsafe_allow_html=True)

    # Quick-append buttons (one per predicted word)
    btn_cols = st.columns(len(st.session_state.predictions))
    for i, (w, _) in enumerate(st.session_state.predictions):
        with btn_cols[i]:
            if st.button(w, key=f"append_{w}_{i}", use_container_width=True):
                st.session_state.input_text = (st.session_state.input_text or user_input).strip() + " " + w
                new_preds = predict_next_words(
                    tokenizer, model, max_len,
                    st.session_state.input_text, n=num_words
                )
                st.session_state.predictions = new_preds
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Updated sentence display ──
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-label">Current sentence</div>', unsafe_allow_html=True)
    current = st.session_state.input_text or user_input.strip()
    # bold the last word
    parts = current.rsplit(" ", 1)
    if len(parts) == 2:
        display = f'{parts[0]} <span class="highlight">{parts[1]}</span>'
    else:
        display = f'<span class="highlight">{current}</span>'
    st.markdown(f'<div class="result-box">{display}</div>', unsafe_allow_html=True)

    if st.button("🔄  Reset", use_container_width=False):
        st.session_state.input_text = ""
        st.session_state.predictions = []
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────
st.markdown('<hr class="custom">', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center;color:#6b6b80;font-size:0.78rem;'
    'font-family:\'Space Mono\',monospace;">LSTM · Next Word Prediction · Streamlit</p>',
    unsafe_allow_html=True,
)
