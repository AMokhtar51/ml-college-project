"""Streamlit GUI for the ML College Project.

Three tabs — one per part of the project:

1. Text  · sarcasm detection using the trained artifacts in ``models/text/``
2. Numerical · medical insurance cost prediction (best model wired in)
3. Image · satellite image classification (best model wired in)

Run with:
    streamlit run gui/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from PIL import Image

from predict import (
    DEFAULT_TEXT_MODEL,
    TEXT_MODEL_NAMES,
    predict_charge,
    predict_image_class,
    predict_sarcasm,
)

st.set_page_config(
    page_title="ML College Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --primary: #6366f1;
        --primary-dark: #4f46e5;
        --bg: #0f172a;
        --card: #1e293b;
        --border: #334155;
        --text: #e2e8f0;
        --muted: #94a3b8;
        --green: #22c55e;
        --red: #ef4444;
        --radius: 18px;
    }
    .stApp { background: linear-gradient(180deg, #0b1020 0%, #151b33 100%); }
    .stMarkdownContainer { max-width: 1200px; margin: 0 auto; }
    h1, h2, h3, h4 { color: #e2e8f0; }

    .app-header { text-align: center; padding: 2.2rem 1rem 1.4rem 1rem; }
    .app-logo {
        font-size: 3.4rem;
        background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        background-clip: text;
        display: inline-block;
        filter: drop-shadow(0 6px 14px rgba(99, 102, 241, 0.35));
    }
    .app-title {
        font-size: 2.6rem;
        font-weight: 800;
        margin: 0.2rem 0 0.4rem 0;
        background: linear-gradient(90deg, #6366f1, #a855f7 55%, #ec4899);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .app-subtitle { color: #94a3b8; font-size: 1.05rem; margin: 0; }

    .card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: var(--radius);
        padding: 24px 26px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        margin-bottom: 1.4rem;
    }
    .card-title { font-size: 1.3rem; font-weight: 700; margin: 0 0 0.3rem 0; color: #e2e8f0; }
    .card-sub { color: #94a3b8; font-size: 0.92rem; margin: 0 0 1.2rem 0; }

    [data-baseweb="tab-list"] {
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid #334155;
        border-radius: 999px;
        padding: 5px;
        width: fit-content;
        margin-bottom: 1.6rem;
    }
    [data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 0.55rem 1.4rem !important;
        background: transparent !important;
        color: #94a3b8 !important;
        font-weight: 600;
        border: none !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
        color: #ffffff !important;
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.35);
    }

    .stTextArea textarea, .stTextArea input, .stNumberInput input, .stSelectbox input {
        border-radius: 12px !important;
        border: 1px solid #334155 !important;
        background: #0f172a !important;
        color: #e2e8f0 !important;
    }
    .stSlider .stSliderThumb { background: #6366f1; }

    .stButton > button {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        color: #ffffff !important;
        font-weight: 700;
        font-size: 0.98rem;
        border-radius: 12px !important;
        border: none !important;
        padding: 0.65rem 1.6rem !important;
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.35);
    }
    .stButton > button:hover { background: linear-gradient(90deg, #4f46e5, #7c3aed) !important; }
    .stButton > button[kind="secondary"] {
        background: #312e81 !important;
        color: #c7d2fe !important;
        border: 1px solid #3730a3 !important;
        border-radius: 999px !important;
        font-weight: 600;
        font-size: 0.8rem;
        box-shadow: none !important;
    }

    .result-banner {
        display: flex;
        align-items: center;
        gap: 18px;
        border-radius: 16px;
        padding: 20px 22px;
        border: 1px solid;
        margin-top: 0.4rem;
    }
    .result-banner.sarcastic {
        background: linear-gradient(135deg, #450a0a, #7f1d1d);
        border-color: #7f1d1d;
    }
    .result-banner.not-sarcastic {
        background: linear-gradient(135deg, #052e16, #14532d);
        border-color: #14532d;
    }
    .result-icon { font-size: 3rem; line-height: 1; }
    .result-label { font-size: 1.7rem; font-weight: 800; color: #f1f5f9; }
    .result-sub { color: #cbd5e1; font-size: 0.92rem; margin-top: 2px; }
    .result-score { margin-left: auto; text-align: right; }
    .result-score-value { font-size: 1.9rem; font-weight: 800; color: #a5b4fc; }
    .result-score-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; }

    .proba-block { margin-top: 1.1rem; }
    .proba-row { display: flex; justify-content: space-between; font-size: 0.88rem; color: #cbd5e1; margin-bottom: 4px; }
    .proba-track { height: 10px; background: #334155; border-radius: 999px; overflow: hidden; margin-bottom: 0.8rem; }
    .proba-fill { height: 100%; background: linear-gradient(90deg, #818cf8, #6366f1); border-radius: 999px; }
    .proba-fill.alt { background: linear-gradient(90deg, #f87171, #ef4444); }

    .muted { color: #94a3b8; }
    .small { font-size: 0.85rem; }
    .placeholder-box {
        border: 2px dashed #3730a3;
        background: #1e1b4b;
        border-radius: 14px;
        padding: 28px 20px;
        text-align: center;
        color: #94a3b8;
    }
    .footer { text-align: center; color: #94a3b8; font-size: 0.8rem; padding: 2rem 0 1rem 0; }
    @media (max-width: 768px) {
        .app-title { font-size: 2rem; }
        [data-baseweb="tab"] { padding: 0.45rem 1rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
        <div class="app-logo">🧠</div>
        <h1 class="app-title">ML College Project</h1>
        <p class="app-subtitle">
            One interface · three ML tasks — sarcasm detection, insurance cost prediction, satellite image classification
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_text, tab_numerical, tab_image = st.tabs(
    [
        "📝 Text · Sarcasm Detection",
        "🧮 Numerical · Insurance Cost",
        "🛰️ Image · Satellite Classification",
    ]
)

# =========================================================================== #
# TAB 1 — TEXT · SARCASM DETECTION
# =========================================================================== #
with tab_text:
    col_form, col_result = st.columns([1.05, 0.95])

    with col_form:
        st.markdown(
            """
            <div class="card">
                <h3 class="card-title">✍️ Headline Input</h3>
                <p class="card-sub">
                    Paste a news headline and the trained TF-IDF + classifier pipeline from
                    <code>models/text/</code> will predict whether it sounds sarcastic.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        model_name = st.radio(
            "Model",
            TEXT_MODEL_NAMES,
            index=TEXT_MODEL_NAMES.index(DEFAULT_TEXT_MODEL),
            help="Stacking (LR + SVM) is the final ensembled model.",
        )

        if "headline_input" not in st.session_state:
            st.session_state["headline_input"] = ""
        headline = st.text_area(
            "News headline",
            value=st.session_state["headline_input"],
            key="headline_input",
            height=110,
            max_chars=500,
            placeholder="Type or paste a news headline…",
        )
        st.caption(f"{len(headline)} / 500 characters")

        st.markdown("<div style='height: 0.6rem'></div>", unsafe_allow_html=True)
        predict_clicked = st.button(
            "Predict Sarcasm",
            type="primary",
            use_container_width=True,
        )

        prediction = None
        if predict_clicked:
            if not headline or not headline.strip():
                st.warning("Please enter a headline first.")
            else:
                try:
                    prediction = predict_sarcasm(headline.strip(), model_name)
                    history = st.session_state.get("sarcasm_history", [])
                    history.insert(
                        0,
                        {
                            "headline": headline.strip(),
                            "model": model_name,
                            "label": prediction["label"],
                            "class": prediction["class"],
                            "confidence": prediction["confidence"],
                        },
                    )
                    st.session_state["sarcasm_history"] = history[:10]
                except Exception as e:  # noqa: BLE001
                    st.error(f"Prediction failed: {e}")

    with col_result:
        if prediction is None:
            st.markdown(
                """
                <div class="card">
                    <h3 class="card-title">🔮 Verdict</h3>
                    <div class="placeholder-box">
                        <div style="font-size: 2.6rem;">🧪</div>
                        <div style="font-weight: 700; color: #334155; margin-top: 0.4rem;">No prediction yet</div>
                        <div class="small">Enter a headline and hit <b>Predict Sarcasm</b>.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="card">
                    <h3 class="card-title">ℹ️ About this model</h3>
                    <p class="card-sub">
                        Pipeline: TF-IDF vectorizers (word n-grams 1-3 + char n-grams 2-6)
                        → <b>{model_name}</b>
                    </p>
                    <p class="card-sub" style="margin-bottom: 0;">
                        Classes: <b>Not Sarcastic</b> / <b>Sarcastic</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            is_sarcastic = prediction["class"] == 1
            icon = "🔥" if is_sarcastic else "😌"
            banner_class = "sarcastic" if is_sarcastic else "not-sarcastic"
            verdict_text = (
                "This headline leans toward <b>sarcasm</b>."
                if is_sarcastic
                else "This headline looks <b>not sarcastic</b>."
            )
            st.markdown(
                f"""
                <div class="result-banner {banner_class}">
                    <div class="result-icon">{icon}</div>
                    <div>
                        <div class="result-label">{prediction["label"]}</div>
                        <div class="result-sub">{verdict_text}</div>
                    </div>
                    <div class="result-score">
                        <div class="result-score-value">{prediction["confidence"]:.1%}</div>
                        <div class="result-score-label">confidence</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p_not = prediction["probabilities"][0] if len(prediction["probabilities"]) > 0 else 0.0
            p_sarc = prediction["probabilities"][-1] if len(prediction["probabilities"]) > 1 else 0.0
            st.markdown(
                f"""
                <div class="proba-block" style="margin-top: 1.2rem;">
                    <div class="proba-row"><span>😐 Not Sarcastic</span><span>{p_not:.1%}</span></div>
                    <div class="proba-track"><div class="proba-fill" style="width:{p_not * 100}%"></div></div>
                    <div class="proba-row"><span>🔥 Sarcastic</span><span>{p_sarc:.1%}</span></div>
                    <div class="proba-track"><div class="proba-fill alt" style="width:{p_sarc * 100}%"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="small muted">Model used: <b>{prediction["model"]}</b></div>',
                unsafe_allow_html=True,
            )

            history = st.session_state.get("sarcasm_history", [])
            if history:
                st.markdown(
                    """
                    <div class="card">
                        <h3 class="card-title">🕘 Recent predictions</h3>
                        <p class="card-sub">Your latest verdicts. Click <b>Reuse</b> to reload one.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for i, item in enumerate(history):
                    st.markdown(
                        f"""
                        <div style="display:flex; align-items:center; gap:10px; padding: 6px 0; border-bottom: 1px solid #eef2f7;">
                            <div style="flex:1; font-size: 0.88rem; color: #334155;">{item["headline"]}</div>
                            <div style="font-size: 0.8rem; color: #64748b;">{item["label"]} · {item["confidence"]:.1%}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button("Reuse", key=f"reuse_hist_{i}", type="secondary"):
                        st.session_state["headline_input"] = item["headline"]
                        prediction = predict_sarcasm(item["headline"], item["model"])
                        history = st.session_state.get("sarcasm_history", [])

        samples = [
            "Scientists announce cure for all diseases, experts say it's too good to be true",
            "Local team wins championship after dramatic comeback, fans overjoyed",
            "New study finds coffee causes insomnia, government issues warning",
            "Breaking: Weather forecast predicts sunny skies for the entire weekend",
        ]
        left_samples, right_samples = samples[0:2], samples[2:4]
        sample_cols = st.columns(2)
        with sample_cols[0]:
            for j, s in enumerate(left_samples):
                if st.button(s, key=f"sample_btn_{j}", type="secondary"):
                    st.session_state["headline_input"] = s
        with sample_cols[1]:
            for j, s in enumerate(right_samples):
                if st.button(s, key=f"sample_btn_{j + 2}", type="secondary"):
                    st.session_state["headline_input"] = s

# =========================================================================== #
# TAB 2 — NUMERICAL · INSURANCE COST
# =========================================================================== #
with tab_numerical:
    st.markdown(
        """
        <div class="card">
            <h3 class="card-title">🧮 Part A · Medical Insurance Cost</h3>
            <p class="card-sub">
                Predict the insurance charge for a patient. Enter the raw features below —
                the GUI builds the model-ready (scaled + one-hot encoded) feature vector
                exactly like the preprocessing notebook.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    num_cols = st.columns(3)
    age = num_cols[0].number_input("Age", min_value=18, max_value=100, value=42, step=1)
    bmi = num_cols[1].number_input("BMI", min_value=10.0, max_value=60.0, value=27.0, step=0.1)
    children = num_cols[2].number_input("Children", min_value=0, max_value=6, value=1)

    sex = st.selectbox("Sex", ["Female", "Male"])
    smoker = st.selectbox("Smoker", ["No", "Yes"])
    region = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    st.markdown("<div style='height: 0.8rem'></div>", unsafe_allow_html=True)
    charge_clicked = st.button(
        "Predict Insurance Cost",
        type="primary",
        use_container_width=True,
    )

    st.markdown(
        """
        <div class="card">
            <h3 class="card-title">💰 Predicted Charge</h3>
            <p class="card-sub">Estimated insurance charge from the Random Forest Regressor.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if charge_clicked:
        raw_features = {
            "age": age,
            "bmi": bmi,
            "children": children,
            "sex": sex.lower(),
            "smoker": smoker.lower(),
            "region": region.lower(),
        }
        try:
            charge = predict_charge(raw_features)
            st.markdown(
                f"""
                <div class="result-banner not-sarcastic" style="margin-top: 0;">
                    <div class="result-icon">💰</div>
                    <div>
                        <div class="result-label">${charge:,.2f}</div>
                        <div class="result-sub">Estimated insurance charge</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as e:  # noqa: BLE001
            st.info(
                f"Prediction service pending: {e} Once the regression model is saved "
                f"to <code>models/numerical/</code>, predictions will appear here automatically.",
                icon="🚧",
            )

# =========================================================================== #
# TAB 3 — IMAGE · SATELLITE CLASSIFICATION
# =========================================================================== #
with tab_image:
    st.markdown(
        """
        <div class="card">
            <h3 class="card-title">🛰️ Part B · Satellite Image Classification</h3>
            <p class="card-sub">
                Upload a satellite / aerial image to classify it.
                Drag &amp; drop or browse for an image file.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload satellite image",
        type=["image/*"],
        help="Drag & drop an image here or click to browse.",
    )

    if uploaded_file is not None:
        try:
            img = Image.open(uploaded_file)
            st.image(img, caption=uploaded_file.name, use_container_width=True)
        except Exception:
            st.caption(f"Uploaded: {uploaded_file.name}")

        st.markdown("<div style='height: 0.8rem'></div>", unsafe_allow_html=True)
        image_clicked = st.button(
            "Predict Image Class",
            type="primary",
            use_container_width=True,
        )

        st.markdown(
            """
            <div class="card">
                <h3 class="card-title">🎯 Predicted Class</h3>
                <p class="card-sub">The trained image model is not wired in yet.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if image_clicked:
            result = predict_image_class(uploaded_file.getvalue(), uploaded_file.name)
            if result.get("label"):
                st.markdown(
                    f"""
                    <div class="result-banner sarcastic" style="margin-top: 0;">
                        <div class="result-icon">🛰️</div>
                        <div>
                            <div class="result-label">{result["label"]}</div>
                            <div class="result-sub">Predicted satellite image class</div>
                        </div>
                        <div class="result-score">
                            <div class="result-score-value">{result["confidence"]:.1%}</div>
                            <div class="result-score-label">confidence</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info(
                    f"Image inference pending: received {result.get('file_name')} "
                    f"({result.get('size_kb')} KB). Wire <code>predict_image_class</code> "
                    "into the trained model from <code>models/image/</code>.",
                    icon="🚧",
                )

# =========================================================================== #
# Footer
# =========================================================================== #
st.markdown(
    """
    <div class="footer">
        🧠 ML College Project · Text models served from <code>models/text/</code> ·
        Numerical &amp; image models integrated from <code>models/</code>
    </div>
    """,
    unsafe_allow_html=True,
)
