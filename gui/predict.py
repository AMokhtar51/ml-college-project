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
import json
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
# Image — Satellite image classification
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_image_artifacts() -> dict:
    """Load the saved final-KNN image pipeline artifacts (cached; loaded once)."""
    artifacts_dir = PROJECT_ROOT / "part_b_images" / "artifacts"
    return {
        "scaler": joblib.load(artifacts_dir / "scaler.joblib"),
        "pca": joblib.load(artifacts_dir / "pca.joblib"),
        "knn": joblib.load(artifacts_dir / "knn_model.joblib"),
        "label_mapping": json.loads(
            (artifacts_dir / "label_mapping.json").read_text(encoding="utf-8")
        ),
        "metadata": json.loads(
            (artifacts_dir / "metadata.json").read_text(encoding="utf-8")
        ),
    }


def _check_shape(step: str, expected, actual) -> None:
    """Raise a clear error naming the step, expected shape and actual shape."""
    expected_shape = tuple(int(v) for v in expected)
    actual_shape = tuple(int(v) for v in actual)
    if expected_shape != actual_shape:
        raise ValueError(
            f"Image preprocessing shape mismatch at step '{step}': "
            f"expected {expected_shape}, got {actual_shape}"
        )


def _load_image_array(image_bytes: bytes, metadata: dict) -> np.ndarray:
    """Load an uploaded image like the notebook: RGB -> resize -> float32 / 255."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    size = tuple(int(v) for v in metadata["image_size"])
    img = img.resize(size, Image.Resampling.LANCZOS)
    arr = np.array(img, dtype="float32") / 255.0
    _check_shape(
        "load_convert_resize",
        tuple(int(v) for v in metadata["steps"]["load_convert_resize"]["output_shape"]),
        arr.shape,
    )
    return arr


def _build_image_features(arr: np.ndarray, artifacts: dict) -> np.ndarray:
    """Rebuild the final KNN features: flatten -> PCA transform (transform only)."""
    x = arr.reshape(1, -1)
    _check_shape(
        "flatten",
        tuple(int(v) for v in artifacts["metadata"]["steps"]["flatten"]["output_shape"]),
        x.shape,
    )
    reduced = artifacts["pca"].transform(x)
    _check_shape(
        "reduce",
        tuple(int(v) for v in artifacts["metadata"]["steps"]["reduce"]["output_shape"]),
        reduced.shape,
    )
    return reduced


def predict_image_class(image_bytes: bytes, filename: str = "upload") -> dict:
    """Predict the satellite image class with the final saved KNN model."""
    artifacts = load_image_artifacts()
    knn = artifacts["knn"]

    arr = _load_image_array(image_bytes, artifacts["metadata"])
    feats = _build_image_features(arr, artifacts)

    pred = int(knn.predict(feats)[0])
    proba = np.asarray(knn.predict_proba(feats), dtype=float)[0]
    confidence = float(proba.max())

    return {
        "label": str(artifacts["label_mapping"][str(pred)]),
        "class": int(pred),
        "confidence": confidence,
        "probabilities": [float(p) for p in proba],
        "file_name": filename,
        "size_kb": round(len(image_bytes) / 1024, 1),
    }
