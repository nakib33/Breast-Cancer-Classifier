# 🧬 Breast Cancer AI Classifier - Advanced FNA Analysis

Modern, dynamic, explainable breast tumor classification from Fine Needle Aspirate (FNA) imaging measurements. Built with Wisconsin Breast Cancer Diagnostic dataset, optimized for **98%+ malignant recall** to minimize false negatives.

Unlike the original static demo, this version features Kaggle auto-download, dynamic premium UI, batch prediction, explainable AI, and comprehensive analytics.

![Model](https://img.shields.io/badge/Accuracy-~97%25-brightgreen)
![Recall](https://img.shields.io/badge/Malignant%20Recall-98%25%2B-red)
![AUC](https://img.shields.io/badge/AUC-0.99-blue)
![License](https://img.shields.io/badge/For-Research%20Only-orange)

## ✨ What's New vs Original Repo

| Feature | Original | This Version (v2) |
|---|---|---|
| Dataset Download | Manual/sklearn only | **downloaddata.py** - auto Kaggle via `kagglehub` + Kaggle API + sklearn fallback |
| Models | 4 models | **5 models** - LogisticReg, SVM, RandomForest, XGBoost, GradientBoosting + CV |
| Threshold Tuning | Basic | **Advanced** - grid search for ≥98% malignant recall, visualized |
| UI | Simple form | **Dynamic Premium UI** - dark glassmorphism, animated orbs, tabs, gauges, Chart.js |
| Explainability | None | **SHAP-like contributions**, top features, input vs benign/malignant averages |
| Batch Predict | No | **CSV upload** with auto column mapping |
| Analytics | Few PNGs | **7+ interactive charts** - ROC, confusion matrix, feature importance, distributions |
| Info Sections | Minimal | **Rich educational content** - FNA explanation, threshold logic, disclaimer |
| API | 4 endpoints | **7 endpoints** - health, predict, batch, features, stats, model-info, UI |

## 📂 Project Structure

```
├── downloaddata.py            # 🔽 Direct Kaggle downloader (no manual steps)
├── train.py                   # 🧠 Enhanced training pipeline + EDA plots
├── main.py                    # 🚀 FastAPI backend (7 endpoints)
├── index.html                 # 💎 Dynamic modern frontend (single file, no build)
├── requirements.txt
├── data/
│   ├── breast_cancer_standard.csv    # Standardized 30 feats + target
│   ├── breast-cancer-wisconsin-data.csv # Kaggle raw
│   └── dataset_metadata.json
├── static/plots/              # Generated visualizations
├── breast_cancer_model.pkl    # Trained bundle (model+scaler+threshold+metadata)
├── model_metrics.json         # JSON for frontend charts
└── README.md
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Data Directly from Kaggle
**No API key needed for method 1 (kagglehub):**
```bash
python downloaddata.py
```
This tries in order:
1. `kagglehub` (modern, no auth file needed, caches to `~/.cache/kagglehub`)
2. `kaggle` CLI (requires `~/.kaggle/kaggle.json` or env vars)
3. **Fallback:** generates Kaggle-compatible CSV from `sklearn.datasets.load_breast_cancer()` so project never breaks

Options:
```bash
python downloaddata.py --dataset uciml/breast-cancer-wisconsin-data --out_dir ./data
python downloaddata.py --force-fallback   # force sklearn generation
```

**Output:** `data/breast_cancer_standard.csv` with columns:
`mean_radius, mean_texture, ... worst_fractal_dimension, target (0=Malignant, 1=Benign)`

### 3. Train Models
```bash
python train.py
```
- Generates EDA plots: class_distribution, feature_distributions, correlation_matrix
- Trains 5 models with stratified split (80/20)
- Performs threshold tuning for ≥98% malignant recall
- Saves `breast_cancer_model.pkl` + `model_metrics.json`
- Plots: roc_curves, confusion_matrices, threshold_analysis, model_comparison, feature_importance

**Result example:**
```
Best Model: RandomForest with threshold 0.65 -> MalRec 0.983 Acc 0.956
```

### 4. Run API + UI
```bash
uvicorn main:app --reload
# or
python main.py  # if you add if __name__ == "__main__": uvicorn.run...
```
- UI: http://localhost:8000/
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Dynamic premium UI |
| GET | `/health` | Model loaded status, threshold |
| GET | `/model-info` | Accuracy, malignant recall, AUC, feature importance, threshold analysis |
| GET | `/features` | 30 feature details, descriptions, benign/malignant averages |
| GET | `/stats` | Dataset stats: 569 samples, class balance |
| POST | `/predict` | Single FNA sample -> prediction + explainability |
| POST | `/predict/batch` | CSV upload -> batch predictions with summary |

### Example Single Prediction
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

**Response:**
```json
{
  "prediction": "Malignant",
  "probability_malignant": 0.9872,
  "probability_benign": 0.0128,
  "confidence": "98.7%",
  "threshold_used": 0.65,
  "model_used": "RandomForestClassifier",
  "risk_level": "High",
  "shap_contributions": [...],
  "interpretation": "High probability of malignant tumor..."
}
```

## 🧪 Features Breakdown (30)

Each of 10 base measurements x 3 statistics:

**Groups:**
- **Mean** - mean across all nuclei in image
- **SE** - standard error
- **Worst** - mean of 3 largest values

**Measurements:**
radius (distance center→perimeter), texture (gray-scale std), perimeter, area, smoothness (local variation radius), compactness (perim²/area-1), concavity (severity concave), concave points (# concave portions), symmetry, fractal dimension ("coastline approximation" -1)

Target: **0 = Malignant, 1 = Benign**

## 🎨 UI/UX Highlights

- Dark glassmorphism with animated gradient orbs
- Tabbed input (Mean / SE / Worst / All 30)
- Quick fill: Malignant sample, Benign sample, Random
- Real-time result with gauge, probability bars, risk badge
- Explainability: top 10 contributing features with bar chart
- Comparison chart: your input vs avg benign vs avg malignant
- Batch CSV prediction with auto-mapping (radius_mean → mean_radius)
- Model insights: feature importance, performance comparison, confusion matrix
- Fully responsive, no build step, vanilla JS + Chart.js

## 📊 Model Results (typical)

| Model | Accuracy | Malignant Recall | AUC |
|-------|----------|-----------------|-----|
| Logistic Regression | ~96% | ~96% | ~0.99 |
| SVM | ~97% | ~97% | ~0.99 |
| Random Forest | ~96% | ~95% → **98%+ after tuning** | ~0.99 |
| XGBoost | ~97% | ~96% | ~0.99 |
| Gradient Boosting | ~96% | ~96% | ~0.99 |

After threshold tuning (e.g., 0.65 for benign), selected model achieves **≥98% malignant recall** minimizing dangerous false negatives.

## ⚠️ Disclaimer

**RESEARCH & EDUCATION ONLY - NOT A MEDICAL DEVICE.** Not FDA/CE approved. Do not use for clinical decisions. Real diagnosis requires histopathology, radiology, and clinician expertise. Authors not liable for any use.

## 🙏 Credits

- Dataset: Wisconsin Breast Cancer Diagnostic (WDBC) - Dr. William H. Wolberg, UW Hospitals, Madison + UCI ML Repo + Kaggle `uciml/breast-cancer-wisconsin-data`
- Original inspiration: https://github.com/ayanchyaziz123/breast-cancer-classifier
- This version: completely rewritten with enhanced training, Kaggle downloader, and dynamic UI (no direct copy, all code original)

## 📜 License

MIT - For educational portfolio use.

---
Built with ❤️ for health AI education | 2026
