

# Machine Learning College Project


## Part A – Numerical: Medical Insurance Cost Prediction

### Project Overview

The objective of this part is to predict medical insurance charges using regression models based on demographic and health-related features such as age, BMI, smoking status, sex, number of children, and residential region.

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
- Fitting preprocessing transformations on training data only to prevent data leakage.
- Final feature dimension: 11 features.

### Implemented Models

- Linear Regression.
- K-Nearest Neighbors (KNN) Regressor.
- Random Forest Regressor (Additional Ensemble Model).
- Linear Regression from Scratch using NumPy and the Normal Equation (Bonus).

### Test Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4,042 | 6,163 | 0.777 |
| KNN Regressor | 3,529 | 5,965 | 0.792 |
| Random Forest | 2,524 | 4,556 | 0.878 |
| Normal Equation | 4,042 | 6,163 | 0.777 |

Random Forest achieved the best overall performance, while KNN outperformed Linear Regression among the required models.

### Installation

Install the required dependencies from the repository root:

```bash
pip install -r requirements.txt
```

### How to Run the Notebook

1. Open `part_a_numerical/Part_A1_Numerical_final.ipynb` using Jupyter Notebook, Google Colab, or VS Code.
2. Ensure that the `insurance.csv` dataset is accessible.
3. Run all cells sequentially.
4. View the preprocessing, model training, hyperparameter tuning, evaluation metrics, and Predicted vs Actual plots.

### Saved Models

The trained models and fitted preprocessing objects are stored in `models/numeric/`.

- `linear_regression.pkl`
- `knn_regressor.pkl`
- `random_forest.pkl`
- `normal_equation.npy`
- `scaler.pkl`
- `encoder.pkl`
- `feature_config.pkl`

These files allow the deployment application to make predictions without retraining the models.

---

## Part B – Image: Satellite Image Classification

### Project Overview

Building a classification model to classify satellite images into their corresponding categories.

### Dataset

- Dataset: Satellite Image Classification Dataset.
- Source: https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification
- Task: Multi-class image classification.
- Notebook: `part_b_images/Satellite_Image_Classification.ipynb`

### Preprocessing and Feature Extraction

- Loading and inspecting satellite images.
- Image preprocessing and preparation.
- Duplicate detection using SHA-256 hashing.
- Removing duplicate images.
- Splitting data into training and validation sets.
- Preparing images and labels for model training.

### Implemented Techniques

- Image loading and preprocessing.
- SHA-256 pixel-hash-based duplicate detection.
- Image classification and model training.

### Evaluation

The notebook covers model training and validation, including dataset preparation, duplicate removal, and performance evaluation.

### How to Run

1. Install dependencies using `pip install -r requirements.txt`.
2. Open `part_b_images/Satellite_Image_Classification.ipynb`.
3. Download the dataset and check its path.
4. Run all cells sequentially.

---

## Part C – Text: Sarcasm Detection

### Project Overview

Developing a machine learning system to detect sarcasm in English news headlines as a binary classification task.

### Dataset

- Dataset: Sarcasm Headlines Dataset.
- Source:https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection/data
- Samples: Approximately 28,500 headlines.
- Target: `is_sarcastic`.
- Classes: Sarcastic (1) and Non-Sarcastic (0).

### Notebooks

- `SarcasmDetection_Text.ipynb`
- `Modeling.ipynb`

### Preprocessing and Feature Extraction

- Lowercase conversion and punctuation removal.
- Removing URLs and HTML tags.
- Handling contractions and stopwords.
- Preserving negation words.
- Text cleaning and normalization.
- TF-IDF vectorization.

### Implemented Models

- Logistic Regression.
- Linear Support Vector Machine (SVM).
- Hyperparameter tuning.
- Ensemble methods.
- Threshold tuning and feature selection.

### Model Improvement

Additional experiments include:

- Comparing text cleaning strategies.
- TF-IDF and character-level n-grams.
- Handcrafted text features.
- Ensemble methods.
- Stratified K-Fold cross-validation.
- Feature selection and threshold optimization.

### Evaluation

Models are compared using validation performance, particularly the sarcastic-class F1-score. A final evaluation is performed on the test dataset.

### How to Run

1. Install dependencies using `pip install -r requirements.txt`.
2. Open the notebooks inside `part_c_text/`.
3. Ensure the dataset is accessible.
4. Run the notebooks sequentially, starting with text preprocessing, then modeling, and finally the improved experiments.

---

## Common Machine Learning Workflow

All three projects follow these general steps:

1. Dataset loading and exploration.
2. Data cleaning and preprocessing.
3. Feature extraction and preparation.
4. Training machine learning models.
5. Hyperparameter tuning.
6. Freeze pipeline.
7. Single final evaluation on test set.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/AMokhtar51/ml-college-project.git
cd ml-college-project
pip install -r requirements.txt
```

Open the required notebook, make sure its dataset is accessible, and run the cells sequentially.

