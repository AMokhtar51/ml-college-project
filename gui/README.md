# 🧠 ML College Project — Streamlit GUI

A clean, tabbed web interface for the three ML parts of the project.

## Run it

```bash
pip install -r gui/requirements.txt
streamlit run gui/app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Tabs

| Tab | Task | Status |
| --- | --- | --- |
| 📝 **Text · Sarcasm Detection** | TF-IDF (word + char n-grams) → Stacking (LR + SVM) | ✅ Live — uses `models/text/` |
| 🧮 **Numerical · Insurance Cost** | Raw → scaled + one-hot encoded → **Random Forest** | ✅ Live — uses `models/numerical/` |
| 🛰️ **Image · Satellite Classification** | Upload image → **Logistic Regression** (PCA + color histogram features) | ✅ Live — uses `models/images/` |

## How the integrated models are used

- **Text:** TF-IDF vectorizer + stacking ensemble loaded from `models/text/`.
- **Numerical:** Random Forest loaded from `models/numerical/random_forest.pkl`, fed by the saved
  scaler / one-hot encoder / feature config from `models/numerical/`.
- **Image:** Logistic Regression loaded from `models/images/logistic_model.pkl`, fed by features
  built from the uploaded image (64×64 resize → normalize → random projection → color histogram).

## Layout

- `app.py` — Streamlit entrypoint and all UI (custom CSS, tabs, results).
- `predict.py` — loading + inference logic per task.
- `requirements.txt` — GUI dependencies.

## How to extend

- **Text:** swap models in `models/text/` or change the default in
  `predict.DEFAULT_TEXT_MODEL` / `TEXT_MODEL_NAMES`.
- **Numerical:** swap the regressor in `load_charge_models()` / `predict_charge()`.
- **Image:** swap the classifier in `load_image_model()` / `predict_image_class()`.

