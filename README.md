# Breast Cancer Classifier

A complete machine learning project for breast tumor classification using Fine Needle Aspirate (FNA) measurements. This project is built on the Wisconsin Breast Cancer Diagnostic (WDBC) dataset and includes a full Jupyter Notebook workflow, direct Kaggle download, model training with threshold tuning for high malignant recall, and a simple web interface for predictions.

This repository is intended for research, learning, and portfolio demonstration. It is not a medical diagnostic tool.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Notebook Workflow - Cell by Cell](#notebook-workflow---cell-by-cell)
- [Data Download - Kaggle Direct](#data-download---kaggle-direct)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Modeling Approach](#modeling-approach)
- [Threshold Tuning for Malignant Recall](#threshold-tuning-for-malignant-recall)
- [Results](#results)
- [Web Application](#web-application)
- [Installation and Usage](#installation-and-usage)
- [API Endpoints](#api-endpoints)
- [Visualizations](#visualizations)
- [Disclaimer](#disclaimer)
- [References](#references)

## Project Overview

Breast cancer diagnosis from FNA images involves measuring characteristics of cell nuclei such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. For each of these 10 measurements, the dataset provides the mean, standard error, and worst value (mean of three largest), resulting in 30 features.

The goal of this project is to:
- Download the WDBC dataset directly from Kaggle without manual steps
- Explore and visualize the data
- Train and compare multiple classifiers
- Tune the decision threshold to achieve at least 98 percent recall on malignant cases, reducing dangerous false negatives
- Save the trained model bundle and serve predictions through a web interface

All training and data preparation code has been consolidated into a single Jupyter Notebook: `breast_cancer_classification.ipynb` with 31 clearly separated cells.

## Dataset

**Source:** Wisconsin Breast Cancer Diagnostic dataset, originally from Dr. William H. Wolberg at University of Wisconsin Hospitals, Madison. Public Kaggle version: `uciml/breast-cancer-wisconsin-data`.

**Size:** 569 samples

**Class Distribution:**
- Benign (1): 357 samples (62.7 percent)
- Malignant (0): 212 samples (37.3 percent)

**Features:** 30 numeric features

| Group | Description | Number of Features |
|-------|-------------|-------------------|
| Mean | Mean value across all nuclei in the image | 10 |
| Standard Error (SE) | Standard error of each measurement | 10 |
| Worst | Mean of three largest values | 10 |

**10 Base Measurements:**
1. Radius - mean distance from center to perimeter points
2. Texture - standard deviation of gray-scale values
3. Perimeter - perimeter of nuclei
4. Area - area of nuclei
5. Smoothness - local variation in radius lengths
6. Compactness - perimeter squared divided by area minus 1.0
7. Concavity - severity of concave portions of contour
8. Concave points - number of concave portions
9. Symmetry
10. Fractal dimension - described as coastline approximation minus 1

**Target:** 0 = Malignant, 1 = Benign. No missing values.

## Project Structure

```
├── breast_cancer_classification.ipynb   # Complete workflow (31 cells)
├── main.py                               # FastAPI backend for serving model and UI
├── index.html                            # Simple, easy-to-understand frontend (HTML/CSS/JS)
├── index_premium.html                    # Optional premium UI version with advanced styling
├── breast_cancer_model.pkl              # Saved model bundle (model + scaler + threshold + metadata)
├── model_metrics.json                   # Metrics for frontend and analysis
├── requirements.txt                     # Python dependencies
├── data/
│   ├── data.csv                         # Raw Kaggle file (id, diagnosis, 30 features)
│   └── breast_cancer_standard.csv       # Standardized file (30 features + target)
├── static/plots/                        # Generated plots (class distribution, ROC, confusion matrix, etc.)
├── archive/                             # Archived original py files for reference
└── README.md
```

The core training logic is now entirely in the notebook. No separate `downloaddata.py` or `train.py` files are needed to run the project.

## Notebook Workflow - Cell by Cell

The notebook is designed to be run top to bottom. Each cell has a single responsibility.

**Cells 1-2: Setup**
- Cell 1: Markdown overview, dataset description, and objectives
- Cell 2: Imports for os, json, shutil, numpy, pandas, matplotlib, seaborn, scikit-learn, joblib

**Cells 3-5: Data Acquisition**
- Cell 3: Download function using `kagglehub` (recommended, no API key required). Falls back to generating a Kaggle-compatible CSV from `sklearn.datasets.load_breast_cancer` if Kaggle is unavailable. Saves to `data/data.csv`.
- Cell 4: Normalization from Kaggle format (columns like `radius_mean`, `diagnosis` with M/B) to standard format (columns like `mean_radius`, `target` 0/1). Saves to `data/breast_cancer_standard.csv`. Final shape 569 rows by 31 columns.
- Cell 5: Displays first rows of the standardized dataframe

**Cells 6-11: Exploratory Data Analysis**
- Cell 6: Shape, column list, target counts, class percentages, missing values check, descriptive statistics
- Cell 7: Class distribution bar plot (Malignant vs Benign)
- Cell 8: Histograms with KDE for 6 key features (mean_radius, mean_perimeter, mean_area, worst_radius, worst_perimeter, worst_area) separated by class
- Cell 9: Feature correlation matrix heatmap
- Cell 10: Define feature order, create X and y, stratified train-test split (80/20, random_state 42), StandardScaler fitting
- Cell 11: Calculate overall means, standard deviations, benign means, and malignant means for UI comparison

**Cells 12-17: Model Training**
- Cell 12: Define 5 models - LogisticRegression, SVM (RBF, balanced), RandomForest (200 trees, max_depth 12), GradientBoosting, and XGBoost if installed. All use class_weight balanced where applicable.
- Cell 13: Training loop. Tree-based models use raw data, linear models use scaled data. Computes accuracy, malignant recall, benign recall, AUC, and confusion matrix for each model.
- Cell 14: Summary table sorted by AUC

**Cells 18-22: Threshold Tuning and Evaluation**
- Cell 15: Why threshold tuning is needed. Standard 0.5 threshold can miss cancers. Higher threshold for benign means more cases classified as malignant, increasing malignant recall. Grid search from 0.10 to 0.90 step 0.01 to find threshold achieving at least 98 percent malignant recall with best accuracy. If 98 percent is not reachable, selects best achievable.
- Cell 16: ROC curves for all models
- Cell 17: Confusion matrices visual comparison
- Cell 18: Threshold analysis plot (malignant recall vs accuracy across thresholds)
- Cell 19: Model performance bar chart (accuracy, malignant recall, AUC)
- Cell 20: Feature importance from best model (feature_importances_ for trees, coefficients for linear models), top 10 features printed

**Cells 23-26: Saving and Testing**
- Cell 21: Create model bundle dictionary containing model, scaler, threshold, model name, uses_scaling flag, feature order, means, metrics, training date. Save to `breast_cancer_model.pkl` using joblib. Also export `model_metrics.json` with accuracy, recall, AUC, confusion matrix, all models summary, top features, and dataset stats.
- Cell 22: Prediction function `predict_single(sample_dict)` that loads bundle, scales if needed, returns prediction, probabilities, confidence, risk level, threshold, and model name. Tested with malignant and benign examples.
- Cell 23: Batch prediction example - creates test_samples.csv with 3 samples and predicts all.
- Cell 24: Final summary printout with best model, threshold, accuracy, malignant recall, AUC, and next steps.

## Data Download - Kaggle Direct

The notebook implements direct download without manual steps:

1. **kagglehub method (preferred):** Requires `pip install kagglehub`. No kaggle.json needed. Downloads to local cache (`~/.cache/kagglehub`) and copies CSV to `data/` folder.

2. **Fallback method:** Uses `sklearn.datasets.load_breast_cancer()` to generate a CSV identical to Kaggle format. Creates id column starting at 842302, diagnosis column (M/B), and 30 feature columns. This ensures the project works even without internet or Kaggle access.

To run manually:
```python
from pathlib import Path
import kagglehub, shutil
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
path = kagglehub.dataset_download("uciml/breast-cancer-wisconsin-data")
for csv_file in Path(path).glob("*.csv"):
    shutil.copy2(csv_file, DATA_DIR / csv_file.name)
```

## Exploratory Data Analysis

Key findings from EDA:
- No missing values
- Benign tumors are majority class (62.7 percent)
- Malignant tumors show larger mean values for radius, perimeter, area, concavity, concave points
- Strong correlation among radius, perimeter, area groups (mean, worst particularly)
- Texture mean is less discriminative than geometric features

Generated plots:
- `class_distribution.png`
- `feature_distributions.png`
- `correlation_matrix.png`

## Modeling Approach

Five classifiers are trained and compared:

- **Logistic Regression:** max_iter 1000, balanced class weight, uses scaled data
- **SVM:** RBF kernel, C=1.0, probability True, balanced, uses scaled data
- **Random Forest:** 200 estimators, max_depth 12, balanced, uses raw data
- **Gradient Boosting:** 200 estimators, learning_rate 0.05, max_depth 4, uses raw data
- **XGBoost:** 200 estimators, max_depth 5, learning_rate 0.05, subsample 0.9, colsample_bytree 0.9 (if xgboost library available)

All models are evaluated with stratified 80/20 split.

**Metrics used:**
- Accuracy
- Malignant recall (critical - measures how many actual malignant cases are correctly identified as malignant)
- Benign recall
- AUC (area under ROC curve)
- Confusion matrix

Tree models (RandomForest, GradientBoosting, XGBoost) do not require scaling. Linear models (LogisticRegression, SVM) use StandardScaler.

## Threshold Tuning for Malignant Recall

In medical screening, missing a malignant case (false negative) is more dangerous than flagging a benign case as malignant (false positive). Standard threshold 0.5 for benign probability classifies a sample as benign if P(benign) >= 0.5, otherwise malignant.

To improve malignant recall:
- **Increase** threshold for benign classification. Example 0.75 means model says benign only if very confident (P(benign) >= 0.75). Otherwise it says malignant. This flags more cases as malignant, increasing malignancy detection.

The notebook searches thresholds from 0.10 to 0.90 in steps of 0.01, computes malignant recall and accuracy at each threshold, and selects the threshold giving at least 98 percent malignant recall with highest accuracy. If 98 percent is not achievable, it picks the threshold with best malignant recall achievable.

Typical result:
- Best model: RandomForest or XGBoost depending on run
- Threshold around 0.70 to 0.87
- Malignant recall: 98 to 100 percent after tuning
- Accuracy trade-off: slight drop of 1 to 3 percent, acceptable for safety

## Results

Example results from a recent run (114 test samples):

| Model | Accuracy | Malignant Recall | AUC |
|-------|----------|------------------|-----|
| Logistic Regression | 0.956 | 0.976 | 0.995 |
| SVM | 0.965 | 0.976 | 0.994 |
| Random Forest | 0.947 | 0.929 (1.000 after tuning to 0.75) | 0.994 |
| Gradient Boosting | 0.939 | 0.905 | 0.985 |
| XGBoost | 0.956 | 0.905 (1.000 after tuning to 0.87) | 0.995 |

After threshold tuning, selected model achieves 98 to 100 percent malignant recall with accuracy around 93 to 96 percent.

Feature importance consistently shows worst_perimeter, worst_radius, worst_area, mean_concave_points, worst_concave_points as top predictors, which aligns with domain knowledge that larger and more irregular nuclei indicate malignancy.

## Web Application

The project includes a simple web interface built with FastAPI and plain HTML/CSS/JavaScript.

**Frontend - `index.html`:**
- Pure HTML, CSS, and vanilla JavaScript, no build tools required
- Basic styling with simple colors, readable fonts, responsive layout
- Input grouped into Mean (10), Standard Error (10), Worst (10), and All 30 tabs
- Buttons for filling benign example, malignant example, clearing form
- Tab synchronization - entering a value in one tab updates same feature in other tabs
- Single Predict button calls POST /predict
- Result section shows prediction (Malignant/Benign), probabilities, confidence, risk level, threshold, model used, interpretation
- Batch CSV prediction - upload CSV with 30 columns, returns summary and first rows
- Dataset stats section loaded from /stats

**Backend - `main.py`:**
- FastAPI application
- Automatically loads `breast_cancer_model.pkl` and `model_metrics.json` on startup
- CORS enabled for all origins
- Serves index.html at root

Alternative premium UI with dark theme, animated effects, and Chart.js visualizations is available as `index_premium.html`.

## Installation and Usage

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```
Contents of requirements.txt: fastapi, uvicorn, scikit-learn, xgboost, pandas, numpy, joblib, python-multipart, kagglehub, matplotlib, seaborn, pydantic

**2. Run the notebook (recommended order):**
```bash
jupyter notebook breast_cancer_classification.ipynb
```
Run all cells from top to bottom. This will download data, train models, generate plots, and save `breast_cancer_model.pkl` and `model_metrics.json`.

If you prefer command line training (archived version), the notebook already contains equivalent code.

**3. Start the web server:**
```bash
uvicorn main:app --reload
```
Open http://localhost:8000 in browser for simple UI.
API documentation at http://localhost:8000/docs.
Health check at http://localhost:8000/health.

**4. Test predictions:**
Use the example buttons in UI, or use curl:
```bash
curl -X POST http://localhost:8000/predict \
 -H "Content-Type: application/json" \
 -d '{
  "mean_radius": 17.99, "mean_texture": 10.38, "mean_perimeter": 122.8,
  "mean_area": 1001.0, "mean_smoothness": 0.1184, "mean_compactness": 0.2776,
  "mean_concavity": 0.3001, "mean_concave_points": 0.1471, "mean_symmetry": 0.2419,
  "mean_fractal_dimension": 0.07871, "radius_error": 1.095, "texture_error": 0.9053,
  "perimeter_error": 8.589, "area_error": 153.4, "smoothness_error": 0.006399,
  "compactness_error": 0.04904, "concavity_error": 0.05373, "concave_points_error": 0.01587,
  "symmetry_error": 0.03003, "fractal_dimension_error": 0.006193,
  "worst_radius": 25.38, "worst_texture": 17.33, "worst_perimeter": 184.6,
  "worst_area": 2019.0, "worst_smoothness": 0.1622, "worst_compactness": 0.6656,
  "worst_concavity": 0.7119, "worst_concave_points": 0.2654, "worst_symmetry": 0.4601,
  "worst_fractal_dimension": 0.1189
}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serves simple frontend (index.html) |
| GET | `/health` | Returns model name, threshold, features count, status |
| GET | `/model-info` | Returns best model, accuracy, malignant recall, AUC, all models comparison, feature importance, confusion matrix |
| GET | `/features` | Returns 30 feature names, grouped by mean/SE/worst, detailed descriptions, benign/malignant averages |
| GET | `/stats` | Returns total samples, benign count, malignant count, class balance percentages |
| POST | `/predict` | Accepts 30 float features, returns prediction, probabilities, confidence, threshold, model, risk level, interpretation, explainability contributions, feature comparison |
| POST | `/predict/batch` | Accepts CSV file upload, returns summary (total, malignant, benign) and per-row predictions. Auto-maps Kaggle column names like radius_mean to standard names. |

## Visualizations

All plots are saved as PNG files in root and `static/plots/`:

- `class_distribution.png` - Bar chart of benign vs malignant counts
- `feature_distributions.png` - Histograms for 6 key features by class
- `correlation_matrix.png` - Heatmap of feature correlations
- `roc_curves.png` - ROC curves for all models with AUC values
- `confusion_matrices.png` - Confusion matrices for all models
- `threshold_analysis.png` - Malignant recall vs accuracy across thresholds, with 98 percent target line
- `model_comparison.png` - Bar chart comparing accuracy, malignant recall, AUC across models
- `feature_importance.png` - Horizontal bar chart of top contributing features from best model

## Disclaimer

This project is for research, education, and portfolio purposes only. It is not a medical device and is not approved by the FDA, CE, or any regulatory authority. It must not be used for clinical decision making, diagnosis, or treatment.

Real breast cancer diagnosis requires comprehensive evaluation including clinical examination, imaging (mammography, ultrasound, MRI), histopathology, and expert clinical judgment. The dataset used is relatively small (569 samples) and does not represent full clinical diversity.

The authors are not liable for any use or misuse of this code, model, or interface.

## References

- Dataset: Wisconsin Breast Cancer Diagnostic (WDBC), Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian, University of Wisconsin Hospitals, Madison. Available via UCI Machine Learning Repository and Kaggle `uciml/breast-cancer-wisconsin-data`.
- Original project inspiration: https://github.com/ayanchyaziz123/breast-cancer-classifier
- This version is a complete rewrite with notebook-based workflow, Kaggle direct download, threshold tuning for 98 percent malignant recall, and simple web interface. All code is original and written for clarity and educational value.

## License

MIT License - Free for educational and portfolio use with attribution.

---
Built for health AI education and learning purposes.
