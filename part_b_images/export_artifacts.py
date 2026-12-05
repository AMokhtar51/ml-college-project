"""Export the final satellite-image KNN pipeline artifacts.

Mirrors the final notebook pipeline from ``part_b_images/Image_classification_final.ipynb``
for the final KNN classifier, and saves the fitted artifacts into
``part_b_images/artifacts/``.

Final minimal KNN pipeline (non-redundant):
    1. Image -> RGB -> resize (64, 64) LANCZOS -> float32 / 255 -> flatten (n, 12288)
    2. StandardScaler (fit on train flat) -> transform
    3. PCA(n_components=100, random_state=42) -> transform
    4. KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1) -> predict

Saves into ``part_b_images/artifacts/``:
    - scaler.joblib
    - pca.joblib
    - knn_model.joblib
    - label_mapping.json
    - metadata.json
"""

import json
import os
from pathlib import Path

import joblib
from PIL import Image

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
IMAGE_SIZE = (64, 64)
COLOR_MODE = "RGB"
DTYPE = "float32"
VALUE_RANGE = [0.0, 1.0]
FLATTENED_LENGTH = 64 * 64 * 3  # 12288
PCA_COMPONENTS = 100
RANDOM_STATE = 42


def main() -> None:
    # Fitted final-KNN pipeline components (as produced by the notebook's final
    # training run) live in models/images/; export them into a single artifacts folder.
    base = Path(__file__).resolve().parent.parent
    scaler = joblib.load(base / "models" / "images" / "scaler.pkl")
    pca = joblib.load(base / "models" / "images" / "pca_raw.pkl")
    knn = joblib.load(base / "models" / "images" / "knn_model.pkl")
    label_encoder = joblib.load(base / "models" / "images" / "label_encoder.pkl")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")
    joblib.dump(pca, ARTIFACTS_DIR / "pca.joblib")
    joblib.dump(knn, ARTIFACTS_DIR / "knn_model.joblib")

    label_mapping = {str(i): str(c) for i, c in enumerate(label_encoder.classes_)}
    with open(ARTIFACTS_DIR / "label_mapping.json", "w") as f:
        json.dump(label_mapping, f, indent=2)

    metadata = {
        "image_size": list(IMAGE_SIZE),
        "color_mode": COLOR_MODE,
        "dtype": DTYPE,
        "value_range": VALUE_RANGE,
        "flattened_length": int(FLATTENED_LENGTH),
        "steps": {
            "load_convert_resize": {
                "input_shape": [64, 64, 3],
                "output_shape": [64, 64, 3],
            },
            "flatten": {
                "input_shape": [64, 64, 3],
                "output_shape": [1, int(FLATTENED_LENGTH)],
            },
            "reduce": {
                "input_shape": [1, int(FLATTENED_LENGTH)],
                "output_shape": [1, int(PCA_COMPONENTS)],
            },
        },
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved final image artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
