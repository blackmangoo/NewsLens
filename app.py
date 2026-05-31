"""
NewsLens — Premium Streamlit UI for Real-Time News Classification
=================================================================
A production-grade Streamlit app that uses a fine-tuned BERT model
to classify news headlines into 4 categories in real time.

Features:
    - Preloads the model on startup (no lazy loading)
    - Premium dark-themed UI with glassmorphism
    - Confidence bar visualization
    - Batch classification mode
    - Strict absolute pathing for HF Spaces compatibility

Usage:
    streamlit run app.py
"""

import os
import json
import re
import streamlit as st
import torch
import numpy as np

# ──────────────────────────────────────────────────────────────
# Page Configuration (MUST be first Streamlit command)
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NewsLens — AI News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Absolute Paths (HF Spaces safe)
# ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "newslens-bert-agnews"))
METRICS_PATH = os.path.abspath(os.path.join(BASE_DIR, "metrics.json"))

# ──────────────────────────────────────────────────────────────
# Premium CSS Styling
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }

    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Hero Header */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem;
        margin-bottom: 1.5rem;
    }
    .hero-header h1 {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
    }
    .hero-header p {
        color: #a0aec0;
        font-size: 1.1rem;
        font-weight: 300;
        max-width: 600px;
        margin: 0 auto;
    }

    /* Glass Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 1.2rem;
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(102, 126, 234, 0.3);
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.15);
    }

    /* Category Labels */
    .category-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 0.6rem 1.2rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
    }
    .cat-world { background: linear-gradient(135deg, #00b4d8, #0077b6); color: white; }
    .cat-sports { background: linear-gradient(135deg, #06d6a0, #028090); color: white; }
    .cat-business { background: linear-gradient(135deg, #f4a261, #e76f51); color: white; }
    .cat-scitech { background: linear-gradient(135deg, #7209b7, #560bad); color: white; }

    /* Confidence Bar */
    .conf-bar-container {
        background: rgba(255,255,255,0.06);
        border-radius: 8px;
        height: 28px;
        margin: 6px 0;
        overflow: hidden;
    }
    .conf-bar {
        height: 100%;
        border-radius: 8px;
        display: flex;
        align-items: center;
        padding-left: 12px;
        font-weight: 600;
        font-size: 0.8rem;
        color: white;
        transition: width 0.6s ease;
    }
    .conf-world { background: linear-gradient(90deg, #00b4d8, #0077b6); }
    .conf-sports { background: linear-gradient(90deg, #06d6a0, #028090); }
    .conf-business { background: linear-gradient(90deg, #f4a261, #e76f51); }
    .conf-scitech { background: linear-gradient(90deg, #7209b7, #560bad); }

    /* Metric Cards */
    .metric-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .label {
        color: #a0aec0;
        font-size: 0.85rem;
        margin-top: 4px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95);
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    /* Text Input Styling */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        color: #e2e8f0 !important;
        border-radius: 12px !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 2px rgba(102,126,234,0.25) !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102,126,234,0.4) !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(102,126,234,0.3); border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────
# Model Preloading (NO lazy loading — HF Spaces safe)
# ──────────────────────────────────────────────────────────────
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_EMOJIS = {"World": "🌍", "Sports": "🏅", "Business": "💼", "Sci/Tech": "🔬"}
LABEL_CSS_CLASSES = {
    "World": ("cat-world", "conf-world"),
    "Sports": ("cat-sports", "conf-sports"),
    "Business": ("cat-business", "conf-business"),
    "Sci/Tech": ("cat-scitech", "conf-scitech"),
}


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the fine-tuned BERT model and tokenizer at startup."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    # Check if local model exists, otherwise use a fallback from HF Hub
    if os.path.exists(MODEL_DIR):
        model_path = MODEL_DIR
    else:
        # Fallback: use the base model (will have lower accuracy without fine-tuning)
        model_path = "fabriceyhc/bert-base-uncased-ag_news"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    return tokenizer, model


@st.cache_data(show_spinner=False)
def load_metrics():
    """Load saved training metrics if available."""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return None


# Preload everything with a spinner
with st.spinner("🔄 Loading NewsLens AI model... This may take a moment on first launch."):
    tokenizer, model = load_model()
    metrics = load_metrics()


# ──────────────────────────────────────────────────────────────
# Inference Function
# ──────────────────────────────────────────────────────────────
def classify_text(text: str) -> dict:
    """Classify a news headline and return probabilities for each category."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

    results = {}
    for i, label in enumerate(LABEL_NAMES):
        results[label] = float(probs[i])

    return results


# ──────────────────────────────────────────────────────────────
# UI Layout
# ──────────────────────────────────────────────────────────────

# Hero Header
st.markdown(
    """
<div class="hero-header">
    <h1>📰 NewsLens</h1>
    <p>AI-powered news classification using a fine-tuned BERT transformer model. 
    Instantly categorize any news headline into World, Sports, Business, or Sci/Tech.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ About NewsLens")
    st.markdown(
        """
    **Model:** `bert-base-uncased`  
    **Dataset:** AG News (120K samples)  
    **Categories:** 4 topic classes  
    **Architecture:** BERT Transformer  
    """
    )

    st.markdown("---")
    st.markdown("### 📊 Training Metrics")

    if metrics:
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        st.metric("Macro F1", f"{metrics['f1_macro']:.2%}")
        st.metric("Precision", f"{metrics['precision_macro']:.2%}")
        st.metric("Recall", f"{metrics['recall_macro']:.2%}")
    else:
        st.info("Train the model first to see metrics here.")

    st.markdown("---")
    st.markdown("### 💡 Sample Headlines")
    sample_headlines = [
        "Stock markets rally as Fed signals rate cuts ahead",
        "SpaceX successfully launches new satellite constellation",
        "Manchester United signs new striker in record deal",
        "UN Security Council meets to discuss Middle East crisis",
    ]
    for headline in sample_headlines:
        if st.button(headline[:50] + "...", key=f"sample_{hash(headline)}"):
            st.session_state["input_text"] = headline

# Main Content
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### ✍️ Enter a News Headline")

    # Text input
    default_text = st.session_state.get("input_text", "")
    user_input = st.text_area(
        "Type or paste a news headline below:",
        value=default_text,
        height=100,
        placeholder="e.g., Apple announces record quarterly earnings...",
        label_visibility="collapsed",
    )

    classify_btn = st.button("🔍 Classify Headline", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Batch mode
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📋 Batch Classification")
    batch_input = st.text_area(
        "Enter multiple headlines (one per line):",
        height=120,
        placeholder="Headline 1\nHeadline 2\nHeadline 3",
        key="batch_input",
        label_visibility="collapsed",
    )
    batch_btn = st.button("⚡ Classify All", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    if classify_btn and user_input.strip():
        results = classify_text(user_input.strip())
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        top_label = sorted_results[0][0]
        top_conf = sorted_results[0][1]

        # Top prediction badge
        badge_class, bar_class = LABEL_CSS_CLASSES[top_label]
        emoji = LABEL_EMOJIS[top_label]
        st.markdown(
            f"""
        <div class="glass-card" style="text-align:center;">
            <p style="color:#a0aec0; font-size:0.85rem; margin-bottom:0.5rem;">PREDICTED CATEGORY</p>
            <div class="category-badge {badge_class}">
                {emoji} {top_label}
            </div>
            <p style="color:#e2e8f0; font-size:1.5rem; font-weight:700;">{top_conf:.1%} confidence</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        # All confidence bars
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(
            '<p style="color:#a0aec0; font-size:0.85rem; margin-bottom:1rem;">CONFIDENCE BREAKDOWN</p>',
            unsafe_allow_html=True,
        )
        for label, conf in sorted_results:
            _, bar_class = LABEL_CSS_CLASSES[label]
            emoji = LABEL_EMOJIS[label]
            width = max(conf * 100, 2)
            st.markdown(
                f"""
            <p style="color:#e2e8f0; margin:0; font-size:0.9rem;">{emoji} {label}</p>
            <div class="conf-bar-container">
                <div class="conf-bar {bar_class}" style="width:{width}%;">
                    {conf:.1%}
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
    elif classify_btn:
        st.warning("Please enter a headline to classify.")
    else:
        st.markdown(
            """
        <div class="glass-card" style="text-align:center; padding: 3rem;">
            <p style="font-size: 3rem; margin-bottom: 1rem;">📰</p>
            <p style="color: #a0aec0; font-size: 1rem;">
                Enter a news headline and click <strong>Classify</strong> to see AI predictions
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

# Batch results
if batch_btn and batch_input.strip():
    headlines = [h.strip() for h in batch_input.strip().split("\n") if h.strip()]
    if headlines:
        st.markdown("---")
        st.markdown("### 📊 Batch Results")

        batch_results_html = '<div class="glass-card">'
        for i, headline in enumerate(headlines):
            results = classify_text(headline)
            top = max(results, key=results.get)
            conf = results[top]
            emoji = LABEL_EMOJIS[top]
            badge_class, _ = LABEL_CSS_CLASSES[top]
            batch_results_html += f"""
            <div style="display:flex; justify-content:space-between; align-items:center; 
                        padding:0.8rem; border-bottom:1px solid rgba(255,255,255,0.06);">
                <span style="color:#e2e8f0; flex:1; font-size:0.9rem;">{i+1}. {headline[:80]}{'...' if len(headline)>80 else ''}</span>
                <span class="category-badge {badge_class}" style="font-size:0.85rem; padding:0.3rem 0.8rem;">
                    {emoji} {top} ({conf:.0%})
                </span>
            </div>
            """
        batch_results_html += "</div>"
        st.markdown(batch_results_html, unsafe_allow_html=True)
