# Machine Learning College Project

Three independent machine learning assignments, one per part of the project.
## Part A – Numerical: Medical Insurance Cost Prediction

### Project Overview
The objective of this part is to predict medical insurance charges
using regression models based on demographic and health-related
features such as age, BMI, smoking status, sex, number of children,
and residential region.

### Dataset
- Dataset: Medical Insurance Cost Dataset.
- Source: [Kaggle Dataset](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset)
- Dataset file: `part_a_numerical/insurance.csv`
- Original samples: 1,338
- Samples after cleaning: 1,337
- Target variable: `charges`
- Dataset split: 70% training, 15% validation, and 15% testing.

### Preprocessing and Feature Extraction
- Missing values and invalid values detection.
- Duplicate removal.
- Exploratory Data Analysis (EDA).
- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Fitting preprocessing transformations on training data only
  to prevent data leakage.
- Final feature dimension: 11 features.

### Implemented Models
- Linear Regression.
- K-Nearest Neighbors (KNN) Regressor.
- Random Forest Regressor (Additional Ensemble Model).
- Linear Regression from Scratch using NumPy and the
  Normal Equation (Bonus).

### Test Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4,042 | 6,163 | 0.777 |
| KNN Regressor | 3,529 | 5,965 | 0.792 |
| Random Forest | 2,524 | 4,556 | 0.878 |
| Normal Equation | 4,042 | 6,163 | 0.777 |

Random Forest achieved the best overall performance, while KNN
outperformed Linear Regression among the required models.

### Installation

Install the required dependencies from the repository root:

```bash
pip install -r requirements.txt
```

### How to Run the Notebook

1. Open `part_a_numerical/Part_A1_Numerical_final.ipynb` using
   Jupyter Notebook, Google Colab, or VS Code.
2. Ensure that the `insurance.csv` dataset is accessible.
3. Run all cells sequentially.
4. View the preprocessing, model training, hyperparameter
   tuning, evaluation metrics, and Predicted vs Actual plots.

### Saved Models

The trained models and fitted preprocessing objects are stored
in `models/numeric/`.

- `linear_regression.pkl`
- `knn_regressor.pkl`
- `random_forest.pkl`
- `normal_equation.npy`
- `scaler.pkl`
- `encoder.pkl`
- `feature_config.pkl`

These files allow the deployment application to make predictions
without retraining the models.

## Part B – Image: Satellite Image Classification

**Notebook:** `part_b_images/Satellite_Image_Classification.ipynb`

- **Dataset:** Satellite Image Classification (Kaggle; multi-class image labels).
- **Focus:** image loading, duplicate detection/removal (SHA-256 pixel-hash based), train/validation split, model training.

## Part C – Text: Sarcasm Detection on News Headlines

**Notebooks:** `part_c_text/SarcasmDetection_Text.ipynb`, `part_c_text/Modeling.ipynb`, `part_c_text/SarcasmDetection_Improved.ipynb`

- **Dataset:** Sarcasm Headlines (~28.5k news headlines, binary `is_sarcastic`).
- **Focus:** text cleaning (lowercasing, punctuation/URL/HTML removal, contractions, stopwords, negations), TF-IDF vectorization, Logistic Regression / Linear SVM, hyperparameter tuning on validation, single final test evaluation.
- **Audit outcome:** found and fixed stale cleaned artifact, untuned final models, broken LR tuning loop, cleaning regex bugs (apostrophe/number handling), metric inconsistency.
- **Improved pipeline:** new labeled experiment cells for cleaning variants, vectorizer ablations, char n-grams, handcrafted features, model comparison, ensembles, threshold tuning, feature selection; uses validation sarcastic-class F1 with train-only stratified k-fold confirmation.

## Common ML workflow across parts

1. Load data.
2. Clean / deduplicate.
3. Train/validation/test split (stratified where applicable, fixed `random_state`).
4. Vectorize / featurize (fit on train only).
5. Tune hyperparameters on validation only.
6. Freeze pipeline.
7. Single final evaluation on test set.
