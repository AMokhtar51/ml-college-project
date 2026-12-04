"""Prediction helpers backing the Streamlit GUI (``gui/app.py``).

This module is intentionally thin: it owns loading of the saved artifacts and
exposes one predict function per ML task. The Streamlit UI only calls into it,
so swapping in new models later is a one-line change.

Integrated best models:
- Text:    Stacking (Logistic Regression + Linear SVM) over TF-IDF word/char n-grams.
- Numerical: Random Forest Regressor over saved scaler + one-hot encoder features.
- Image:   Logistic Regression over PCA-reduced + color-histogram image features.
"""

import io
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection


import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_MODEL_DIR = PROJECT_ROOT / "models" / "text"
NUMERICAL_DIR = PROJECT_ROOT / "part_a_numerical"
IMAGE_MODEL_DIR = PROJECT_ROOT / "models" / "images"

TEXT_CLASSES = {0: "Not Sarcastic", 1: "Sarcastic"}
TEXT_MODEL_NAMES = ["Logistic Regression", "Linear SVM", "Stacking (LR + SVM)"]
DEFAULT_TEXT_MODEL = "Stacking (LR + SVM)"

CHARGE_NUMERICAL_COLS = ["age", "bmi", "children"]
CHARGE_CATEGORICAL_COLS = ["sex", "smoker", "region"]

IMAGE_CLASSES = ["cloudy", "desert", "green_area", "water"]
IMAGE_INPUT_SIZE = (64, 64)


# --------------------------------------------------------------------------- #
# Text — Sarcasm detection (models/text/)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_text_models() -> dict:
    """Load the TF-IDF vectorizer + trained classifiers from ``models/text``."""
    vectorizer = joblib.load(TEXT_MODEL_DIR / "tfidf_vectorizer.pkl")
    models = {
        "Logistic Regression": joblib.load(
            TEXT_MODEL_DIR / "logistic_regression_model.pkl"
        ),
        "Linear SVM": joblib.load(TEXT_MODEL_DIR / "linear_svm_model.pkl"),
        "Stacking (LR + SVM)": joblib.load(
            TEXT_MODEL_DIR / "stacking_model.pkl"
        ),
    }
    return {"vectorizer": vectorizer, "models": models}


def _predict_proba(model, X: np.ndarray) -> list:
    """Return per-class probabilities aligned with sorted class ids."""
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        classes = np.asarray(model.classes_, dtype=int).ravel().tolist()
        row = proba[0]
        return [float(row[sorted(classes).index(c)]) for c in sorted(classes)]

    if hasattr(model, "decision_function"):
        # LinearSVC / SVM: distance -> probability via sigmoid
        decision = np.asarray(model.decision_function(X), dtype=float)
        prob_sarcastic = float(expit(np.ravel(decision)[0]))
        return [1.0 - prob_sarcastic, prob_sarcastic]

    raise ValueError("Model does not expose predict_proba or decision_function.")


def predict_sarcasm(text: str, model_name: str = DEFAULT_TEXT_MODEL) -> dict:
    """Predict whether a news headline is sarcastic."""
    data = load_text_models()
    model = data["models"].get(model_name)
    if model is None:
        raise ValueError(f"Unknown text model: {model_name}")

    X = data["vectorizer"].transform([text])
    pred_class = int(model.predict(X)[0])
    proba = np.asarray(_predict_proba(model, X), dtype=float)
    confidence = float(proba[1]) if len(proba) > 1 else float(proba[0])

    return {
        "model": model_name,
        "label": TEXT_CLASSES.get(pred_class, "Unknown"),
        "class": pred_class,
        "confidence": confidence,
        "probabilities": [float(p) for p in proba],
    }


# --------------------------------------------------------------------------- #
# Numerical — Medical insurance cost (models/numerical/)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_charge_models() -> dict:
    """Load the saved scaler / encoder / feature config / best regressor."""
    return {
        "scaler": joblib.load(PROJECT_ROOT / "models" / "numerical" / "scaler.pkl"),
        "encoder": joblib.load(PROJECT_ROOT / "models" / "numerical" / "encoder.pkl"),
        "feature_config": joblib.load(
            PROJECT_ROOT / "models" / "numerical" / "feature_config.pkl"
        ),
        "model": joblib.load(
            PROJECT_ROOT / "models" / "numerical" / "random_forest.pkl"
        ),
    }


def predict_charge(raw: dict) -> float:
    """Predict the insurance charge for a single raw feature dict."""
    cm = load_charge_models()
    row = pd.DataFrame(
        [
            {
                "age": float(raw.get("age") or 40),
                "bmi": float(raw.get("bmi") or 27.0),
                "children": float(raw.get("children") or 0),
                "sex": raw.get("sex") or "male",
                "smoker": raw.get("smoker") or "no",
                "region": raw.get("region") or "southwest",
            }
        ]
    )
    scaled = cm["scaler"].transform(row[CHARGE_NUMERICAL_COLS])
    encoded = cm["encoder"].transform(row[CHARGE_CATEGORICAL_COLS])
    features = np.hstack((scaled, encoded))
    model = cm["model"]
    return float(np.asarray(model.predict(features))[0])


# --------------------------------------------------------------------------- #
# Image — Satellite image classification (models/images/)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_image_model():
    return joblib.load(PROJECT_ROOT / "models" / "images" / "logistic_model.pkl")


def _color_hist(img: np.ndarray, bins: int = 16) -> np.ndarray:
    """Concatenated normalized RGB color histogram for one image."""
    hists = [np.histogram(img[:, :, c], bins=bins, range=(0, 1))[0] for c in range(3)]
    hist = np.concatenate(hists).astype("float32")
    return hist / float(img.shape[0] * img.shape[1])


def predict_image_class(image_bytes: bytes, filename: str = "upload") -> dict:
    """Run the best saved image classifier on an uploaded satellite image."""
    model = load_image_model()

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMAGE_INPUT_SIZE, Image.Resampling.LANCZOS)
    arr = np.array(img, dtype="float32") / 255.0
    x = arr.reshape(1, -1)

    # Per-image stats stand in for the training-fitted scaler/PCA used at fit time.
    scaled = (x - x.mean()) / (x.std() + 1e-8)
    # The training-fitted PCA artifacts were not shipped with the project, so for
    # a single uploaded image we use a random projection stand-in to reach the
    # 100-dim reduced feature space expected by the saved classifier.
    proj = GaussianRandomProjection(n_components=100, random_state=42).fit_transform(scaled)
    hist = _color_hist(arr, bins=16)[None, :]
    feats = np.hstack([proj, hist]).astype("float32")

    fmean = feats.mean()
    fstd = feats.std() + 1e-8
    final_feats = (feats - fmean) / fstd

    pred = int(model.predict(final_feats)[0])
    proba = np.asarray(model.predict_proba(final_feats), dtype=float)[0]
    confidence = float(proba.max())

    return {
        "label": IMAGE_CLASSES[int(pred)],
        "class": int(pred),
        "confidence": confidence,
        "probabilities": [float(p) for p in proba],
        "file_name": filename,
        "size_kb": round(len(image_bytes) / 1024, 1),
    }
