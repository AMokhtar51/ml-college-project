# Machine Learning College Project

Three machine learning problems solved end to end, one per data type, with a Streamlit app for live predictions.

| Part | Task                    | Dataset                                                                                                                                                   | Models                                |
| ---- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| A    | Regression (numerical)  | [Medical Insurance Cost](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset)                                                  | Linear Regression, KNN, Random Forest |
| B    | Classification (images) | [Satellite Image Classification (Kaggle)](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)                                   | Logistic Regression, KNN,  K-Means    |
| C    | Classification (text)   | [Sarcasm Headlines V2](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection/data?select=Sarcasm_Headlines_Dataset_v2.json) | Logistic Regression, Linear SVM       |

## Project Structure

```
├── part_a_numerical/   # Part_A1_Numerical_final.ipynb
├── part_b_images/      # Image_classification_final.ipynb
├── part_c_text/        # SarcasmDetection_Text.ipynb, Modeling.ipynb
├── gui/                # Streamlit app
├── models/             # saved models and fitted preprocessors
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/AMokhtar51/ml-college-project
cd ml-college-project
pip install -r requirements.txt
```

## Usage

### Notebooks

Open each notebook in Jupyter, Google Colab, or VS Code and run all cells in order.

- Part A: `part_a_numerical/Part_A1_Numerical_final.ipynb` 
- Part B: `part_b_images/Image_classification_final.ipynb` 
- Part C: `part_c_text/SarcasmDetection_Text.ipynb`, then `Modeling.ipynb`

### GUI

```bash
streamlit run gui/app.py
```

The app loads the saved models from `models/` and does not retrain.

## Methodology

All parts follow the same workflow:

1. Load and clean the data (deduplicate, handle missing or invalid values).
2. Split into train / validation / test with a fixed `random_state` (stratified for classification).
3. Extract features. Scalers, encoders, and vectorizers are fit on the training set only.
4. Tune hyperparameters on the validation set only.
5. Evaluate on the test set once, at the end.

## Part A: Medical Insurance Cost

Predict `charges` from age, BMI, smoking status, sex, number of children, and region.

- **Data:** 1,338 samples, 1,337 after cleaning. Split 70 / 15 / 15.
- **Preprocessing:** missing and invalid value checks, duplicate removal, EDA, one-hot encoding, standard scaling. Final dimension: 11 features.
- **Models:** Linear Regression, KNN Regressor, Random Forest (bonus), Linear Regression from scratch with NumPy and the Normal Equation (bonus).

| Model                   |   MAE |  RMSE |    R² |
| ----------------------- | ----: | ----: | ----: |
| Linear Regression       | 4,042 | 6,163 | 0.777 |
| KNN Regressor           | 3,529 | 5,965 | 0.792 |
| Random Forest           | 2,524 | 4,556 | 0.878 |
| Normal Equation (NumPy) | 4,042 | 6,163 | 0.777 |

Random Forest performed best overall. Among the two required models, KNN beat Linear Regression. The NumPy Normal Equation matches scikit-learn's Linear Regression exactly.

## Part B: Satellite Image Classification

Identify the class of each image either `cloudy`, `desert`, `green_area` and `water`.

- **Data:** Kaggle satellite images, 4 classes, 5,631 images.
- **Preprocessing:** duplicate removal (SHA-256 pixel hash), resizing to 64x64x3 (RGB), normalization.
- **Models:** Logistic Regression, KNN Classifier, K-Means Classifier

|**Model**|**Validation accuracy**|**Test accuracy**|**Test macro F1**|
|---|---|---|---|
|KNN|94.04%|93.21%|93.52%|
|Logistic Regression|91.78%|91.66%|91.84%|
|K-Means|86.89%|86.29%|86.42%|
## Part C: Sarcasm Detection on News Headlines

Predict (`is_sarcastic`) from sarcastic news headlines.

- **Data:** ~28K news headlines, 2 classes (sarcastic or not).
- **Preprocessing:** lowercasing, punctuation, URL and HTML removal, contraction handling, negations.
- **Models:** Logistic Regression, Linear SVM

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 86.25% | 86.21% | 86.22% | 86.22% |
| Linear SVM | 86.30% | 86.25% | 86.29% | 86.27% |
| Stacking Ensemble | 86.65% | 86.61% | 86.64% | 86.62% |
## Team

| Name             | Contribution         |
| ---------------- | -------------------- |
| Noha & Maya      | Numerical            |
| Lama & Mariam    | Image Classification |
| Habiba & Mokhtar | Text Classification  |
