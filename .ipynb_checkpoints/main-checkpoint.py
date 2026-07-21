"""
main.py - Enhanced FastAPI Backend
- Dynamic model loading
- Prediction with explainability (SHAP-like contribution)
- Batch prediction via CSV
- Dataset stats, model info, feature importance
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import List, Dict, Optional
import numpy as np
import pandas as pd
import joblib
import os
import json
from pathlib import Path

MODEL_PATH = Path("breast_cancer_model.pkl")
METRICS_PATH = Path("model_metrics.json")
DATA_PATH = Path("data/breast_cancer_standard.csv")
PLOTS_DIR = Path("static/plots")

bundle = None
metrics_data = None
dataset_df = None

FEATURE_ORDER = [
    'mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area', 'mean_smoothness',
    'mean_compactness', 'mean_concavity', 'mean_concave_points', 'mean_symmetry', 'mean_fractal_dimension',
    'radius_error', 'texture_error', 'perimeter_error', 'area_error', 'smoothness_error',
    'compactness_error', 'concavity_error', 'concave_points_error', 'symmetry_error', 'fractal_dimension_error',
    'worst_radius', 'worst_texture', 'worst_perimeter', 'worst_area', 'worst_smoothness',
    'worst_compactness', 'worst_concavity', 'worst_concave_points', 'worst_symmetry', 'worst_fractal_dimension'
]

FEATURE_DESCRIPTIONS = {
    'mean_radius': {'label': 'Mean Radius', 'desc': 'Mean distance from center to perimeter', 'unit': 'µm'},
    'mean_texture': {'label': 'Mean Texture', 'desc': 'Standard deviation of gray-scale values', 'unit': ''},
    'mean_perimeter': {'label': 'Mean Perimeter', 'desc': 'Mean perimeter of nuclei', 'unit': 'µm'},
    'mean_area': {'label': 'Mean Area', 'desc': 'Mean area of nuclei', 'unit': 'µm²'},
    'mean_smoothness': {'label': 'Mean Smoothness', 'desc': 'Local variation in radius lengths', 'unit': ''},
    'mean_compactness': {'label': 'Mean Compactness', 'desc': 'perimeter² / area - 1.0', 'unit': ''},
    'mean_concavity': {'label': 'Mean Concavity', 'desc': 'Severity of concave portions', 'unit': ''},
    'mean_concave_points': {'label': 'Mean Concave Points', 'desc': 'Number of concave portions of contour', 'unit': ''},
    'mean_symmetry': {'label': 'Mean Symmetry', 'desc': 'Symmetry of nucleus', 'unit': ''},
    'mean_fractal_dimension': {'label': 'Mean Fractal Dim', 'desc': '"Coastline approximation" - 1', 'unit': ''},
    'radius_error': {'label': 'Radius SE', 'desc': 'Standard error of radius', 'unit': ''},
    'texture_error': {'label': 'Texture SE', 'desc': 'Standard error of texture', 'unit': ''},
    'perimeter_error': {'label': 'Perimeter SE', 'desc': 'Standard error of perimeter', 'unit': ''},
    'area_error': {'label': 'Area SE', 'desc': 'Standard error of area', 'unit': ''},
    'smoothness_error': {'label': 'Smoothness SE', 'desc': 'Standard error of smoothness', 'unit': ''},
    'compactness_error': {'label': 'Compactness SE', 'desc': 'Standard error of compactness', 'unit': ''},
    'concavity_error': {'label': 'Concavity SE', 'desc': 'Standard error of concavity', 'unit': ''},
    'concave_points_error': {'label': 'Concave Pts SE', 'desc': 'Standard error of concave points', 'unit': ''},
    'symmetry_error': {'label': 'Symmetry SE', 'desc': 'Standard error of symmetry', 'unit': ''},
    'fractal_dimension_error': {'label': 'Fractal Dim SE', 'desc': 'Standard error of fractal dimension', 'unit': ''},
    'worst_radius': {'label': 'Worst Radius', 'desc': 'Mean of three largest radius values', 'unit': 'µm'},
    'worst_texture': {'label': 'Worst Texture', 'desc': 'Mean of three largest texture values', 'unit': ''},
    'worst_perimeter': {'label': 'Worst Perimeter', 'desc': 'Mean of three largest perimeter values', 'unit': 'µm'},
    'worst_area': {'label': 'Worst Area', 'desc': 'Mean of three largest area values', 'unit': 'µm²'},
    'worst_smoothness': {'label': 'Worst Smoothness', 'desc': 'Mean of three largest smoothness values', 'unit': ''},
    'worst_compactness': {'label': 'Worst Compactness', 'desc': 'Mean of three largest compactness values', 'unit': ''},
    'worst_concavity': {'label': 'Worst Concavity', 'desc': 'Mean of three largest concavity values', 'unit': ''},
    'worst_concave_points': {'label': 'Worst Concave Pts', 'desc': 'Mean of three largest concave points values', 'unit': ''},
    'worst_symmetry': {'label': 'Worst Symmetry', 'desc': 'Mean of three largest symmetry values', 'unit': ''},
    'worst_fractal_dimension': {'label': 'Worst Fractal Dim', 'desc': 'Mean of three largest fractal dimension values', 'unit': ''},
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global bundle, metrics_data, dataset_df
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        print(f"✅ Model loaded: {bundle['model_name']} | Threshold: {bundle['threshold']:.3f}")
    else:
        print(f"⚠️ {MODEL_PATH} not found. Run train.py first.")
    
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics_data = json.load(f)
    
    if DATA_PATH.exists():
        dataset_df = pd.read_csv(DATA_PATH)
    
    yield
    bundle = None

app = FastAPI(
    title="Breast Cancer AI Classifier",
    description="""
    🧬 Advanced breast tumor classification from FNA measurements.
    
    - Classifies tumors as **Malignant** or **Benign**
    - Optimized for **98%+ malignant recall**
    - Explainable AI with feature contributions
    - Batch prediction support
    - Wisconsin Breast Cancer Diagnostic dataset
    
    **For research & education only - Not a medical diagnostic tool**
    """,
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static if exists
if Path("static").exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")

# Pydantic models
class PredictionRequest(BaseModel):
    mean_radius: float = Field(..., gt=0, example=14.12)
    mean_texture: float = Field(..., gt=0, example=19.29)
    mean_perimeter: float = Field(..., gt=0, example=91.38)
    mean_area: float = Field(..., gt=0, example=600.0)
    mean_smoothness: float = Field(..., gt=0, example=0.099)
    mean_compactness: float = Field(..., gt=0, example=0.105)
    mean_concavity: float = Field(..., ge=0, example=0.090)
    mean_concave_points: float = Field(..., ge=0, example=0.054)
    mean_symmetry: float = Field(..., gt=0, example=0.18)
    mean_fractal_dimension: float = Field(..., gt=0, example=0.06)
    radius_error: float = Field(..., gt=0, example=0.3)
    texture_error: float = Field(..., gt=0, example=1.1)
    perimeter_error: float = Field(..., gt=0, example=2.0)
    area_error: float = Field(..., gt=0, example=25.0)
    smoothness_error: float = Field(..., gt=0, example=0.005)
    compactness_error: float = Field(..., gt=0, example=0.02)
    concavity_error: float = Field(..., ge=0, example=0.02)
    concave_points_error: float = Field(..., ge=0, example=0.01)
    symmetry_error: float = Field(..., gt=0, example=0.02)
    fractal_dimension_error: float = Field(..., gt=0, example=0.002)
    worst_radius: float = Field(..., gt=0, example=16.5)
    worst_texture: float = Field(..., gt=0, example=25.0)
    worst_perimeter: float = Field(..., gt=0, example=108.0)
    worst_area: float = Field(..., gt=0, example=850.0)
    worst_smoothness: float = Field(..., gt=0, example=0.12)
    worst_compactness: float = Field(..., gt=0, example=0.25)
    worst_concavity: float = Field(..., ge=0, example=0.18)
    worst_concave_points: float = Field(..., ge=0, example=0.12)
    worst_symmetry: float = Field(..., gt=0, example=0.25)
    worst_fractal_dimension: float = Field(..., gt=0, example=0.07)

    class Config:
        json_schema_extra = {
            "example": {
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
            }
        }

class PredictionResponse(BaseModel):
    prediction: str
    probability_malignant: float
    probability_benign: float
    confidence: str
    threshold_used: float
    model_used: str
    risk_level: str
    shap_contributions: Optional[List[Dict]] = None
    interpretation: Optional[str] = None
    feature_comparison: Optional[Dict] = None

def build_feature_array(req: PredictionRequest) -> np.ndarray:
    values = [
        req.mean_radius, req.mean_texture, req.mean_perimeter, req.mean_area,
        req.mean_smoothness, req.mean_compactness, req.mean_concavity,
        req.mean_concave_points, req.mean_symmetry, req.mean_fractal_dimension,
        req.radius_error, req.texture_error, req.perimeter_error, req.area_error,
        req.smoothness_error, req.compactness_error, req.concavity_error,
        req.concave_points_error, req.symmetry_error, req.fractal_dimension_error,
        req.worst_radius, req.worst_texture, req.worst_perimeter, req.worst_area,
        req.worst_smoothness, req.worst_compactness, req.worst_concavity,
        req.worst_concave_points, req.worst_symmetry, req.worst_fractal_dimension,
    ]
    return np.array(values).reshape(1, -1)

def calculate_explainability(feature_array, feature_names, model, scaler, uses_scaling):
    """SHAP-like explainability using feature * coefficient or feature importance * normalized value"""
    try:
        # Normalize input for comparison
        vals = feature_array[0]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            # Contribution = (normalized value) * importance
            # Normalize value vs mean
            if bundle and 'feature_means' in bundle:
                means = np.array([bundle['feature_means'][f] for f in feature_names])
                stds = np.array([bundle['feature_stds'][f] for f in feature_names])
                normalized = (vals - means) / (stds + 1e-8)
                contributions = normalized * importances
            else:
                contributions = vals * importances
            
            sorted_idx = np.argsort(np.abs(contributions))[::-1]
            top_contribs = []
            for idx in sorted_idx[:10]:
                top_contribs.append({
                    "feature": feature_names[idx],
                    "label": FEATURE_DESCRIPTIONS.get(feature_names[idx], {}).get('label', feature_names[idx]),
                    "value": float(vals[idx]),
                    "contribution": float(contributions[idx]),
                    "importance": float(importances[idx])
                })
            return top_contribs
        elif hasattr(model, 'coef_'):
            coefs = model.coef_[0]
            if uses_scaling:
                # Use scaled values
                scaled = scaler.transform(feature_array)[0] if scaler else vals
                contributions = scaled * coefs
            else:
                contributions = vals * coefs
            
            sorted_idx = np.argsort(np.abs(contributions))[::-1]
            top_contribs = []
            for idx in sorted_idx[:10]:
                top_contribs.append({
                    "feature": feature_names[idx],
                    "label": FEATURE_DESCRIPTIONS.get(feature_names[idx], {}).get('label', feature_names[idx]),
                    "value": float(vals[idx]),
                    "contribution": float(contributions[idx]),
                    "importance": float(np.abs(coefs[idx]))
                })
            return top_contribs
    except Exception as e:
        print(f"Explainability error: {e}")
    return []

# Routes

@app.get("/", tags=["UI"])
def root():
    # Try to serve index.html from multiple locations
    for p in [Path("index.html"), Path("templates/index.html"), Path("static/index.html")]:
        if p.exists():
            return FileResponse(p)
    return {"message": "Frontend not found. Please ensure index.html exists.", "docs": "/docs"}

@app.get("/health", tags=["Health"])
def health():
    if bundle is None:
        return JSONResponse(status_code=503, content={"status": "model not loaded", "hint": "Run train.py"})
    return {
        "status": "ok",
        "model": bundle["model_name"],
        "threshold": bundle["threshold"],
        "uses_scaling": bundle["uses_scaling"],
        "features": len(bundle["feature_order"]),
        "metrics": bundle.get("best_metrics", {}),
    }

@app.get("/model-info", tags=["Info"])
def model_info():
    if metrics_data is None and bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if metrics_data:
        return metrics_data
    
    # Fallback from bundle
    return {
        "best_model": bundle["model_name"],
        "threshold": bundle["threshold"],
        "best_metrics": bundle.get("best_metrics", {}),
        "all_metrics": bundle.get("metrics", {}),
    }

@app.get("/features", tags=["Info"])
def feature_info():
    groups = {
        "mean": [f for f in FEATURE_ORDER if f.startswith("mean_")],
        "se": [f for f in FEATURE_ORDER if f.endswith("_error")],
        "worst": [f for f in FEATURE_ORDER if f.startswith("worst_")],
    }
    detailed = {k: FEATURE_DESCRIPTIONS[k] for k in FEATURE_ORDER}
    
    means_info = {}
    if bundle:
        means_info = {
            "benign_avg": bundle.get("benign_means", {}),
            "malignant_avg": bundle.get("malignant_means", {}),
            "overall_avg": bundle.get("feature_means", {}),
        }
    
    return {
        "total_features": 30,
        "groups": groups,
        "details": detailed,
        "averages": means_info,
        "note": "All measurements from digitized FNA images. Target: 0=Malignant, 1=Benign"
    }

@app.get("/stats", tags=["Info"])
def dataset_stats():
    if dataset_df is not None:
        return {
            "total_samples": len(dataset_df),
            "benign": int((dataset_df['target']==1).sum()),
            "malignant": int((dataset_df['target']==0).sum()),
            "features": 30,
            "class_balance": {
                "benign_pct": float((dataset_df['target']==1).mean()*100),
                "malignant_pct": float((dataset_df['target']==0).mean()*100),
            }
        }
    if metrics_data and 'stats' in metrics_data:
        s = metrics_data['stats']
        return {
            "total_samples": s["total_samples"],
            "benign": s["benign"],
            "malignant": s["malignant"],
            "features": 30,
        }
    raise HTTPException(status_code=404, detail="Dataset stats not available. Run downloaddata.py")

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(req: PredictionRequest):
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    try:
        X = build_feature_array(req)
        if bundle["uses_scaling"]:
            X_scaled = bundle["scaler"].transform(X)
        else:
            X_scaled = bundle["scaler"].transform(X)  # still keep for explainability but use raw for pred if needed
            # Actually use appropriate
        # Prediction uses:
        if bundle["uses_scaling"]:
            X_pred = bundle["scaler"].transform(build_feature_array(req))
        else:
            X_pred = build_feature_array(req)

    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Feature construction failed: {str(e)}")

    try:
        probs = bundle["model"].predict_proba(X_pred)[0]
        prob_malignant = float(probs[0])   # class 0
        prob_benign = float(probs[1])      # class 1
        threshold = bundle["threshold"]
        # threshold is for benign probability: predict Benign if prob_benign >= threshold else Malignant
        prediction = "Benign" if prob_benign >= threshold else "Malignant"
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    # Risk level based on malignant probability
    if prob_malignant >= 0.75:
        risk_level = "High"
        interpretation = "High probability of malignant tumor. Features strongly indicate malignancy. Immediate clinical review recommended (RESEARCH ONLY)."
    elif prob_malignant >= 0.5:
        risk_level = "Moderate"
        interpretation = "Moderate suspicion of malignancy. Some features show abnormal characteristics. Further diagnostic workup suggested."
    elif prob_malignant >= 0.25:
        risk_level = "Low-Moderate"
        interpretation = "Lower suspicion but not negligible. Some features slightly elevated."
    else:
        risk_level = "Low"
        interpretation = "Low probability of malignancy in this FNA sample based on model. Features consistent with benign pattern."

    confidence_pct = max(prob_malignant, prob_benign) * 100

    # Explainability
    contribs = calculate_explainability(
        build_feature_array(req), FEATURE_ORDER, bundle["model"], bundle["scaler"], bundle["uses_scaling"]
    )

    # Feature comparison vs averages
    comparison = {}
    if bundle.get("benign_means") and bundle.get("malignant_means"):
        req_vals = build_feature_array(req)[0]
        for i, fname in enumerate(FEATURE_ORDER):
            comparison[fname] = {
                "input": float(req_vals[i]),
                "benign_avg": float(bundle["benign_means"][fname]),
                "malignant_avg": float(bundle["malignant_means"][fname]),
                "overall_avg": float(bundle["feature_means"][fname]),
            }

    return PredictionResponse(
        prediction=prediction,
        probability_malignant=round(prob_malignant, 4),
        probability_benign=round(prob_benign, 4),
        confidence=f"{confidence_pct:.1f}%",
        threshold_used=round(threshold, 3),
        model_used=bundle["model_name"],
        risk_level=risk_level,
        shap_contributions=contribs,
        interpretation=interpretation,
        feature_comparison=comparison
    )

@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(file: UploadFile = File(...)):
    """Batch prediction from CSV file - must contain 30 feature columns"""
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files supported")

    try:
        df = pd.read_csv(file.file)
        # Check if has required columns
        missing = [c for c in FEATURE_ORDER if c not in df.columns]
        if missing:
            # Try to map Kaggle format
            kaggle_to_std = {
                'radius_mean': 'mean_radius', 'texture_mean': 'mean_texture',
                'perimeter_mean': 'mean_perimeter', 'area_mean': 'mean_area',
                'smoothness_mean': 'mean_smoothness', 'compactness_mean': 'mean_compactness',
                'concavity_mean': 'mean_concavity', 'concave points_mean': 'mean_concave_points',
                'symmetry_mean': 'mean_symmetry', 'fractal_dimension_mean': 'mean_fractal_dimension',
                'radius_se': 'radius_error', 'texture_se': 'texture_error',
                'perimeter_se': 'perimeter_error', 'area_se': 'area_error',
                'smoothness_se': 'smoothness_error', 'compactness_se': 'compactness_error',
                'concavity_se': 'concavity_error', 'concave points_se': 'concave_points_error',
                'symmetry_se': 'symmetry_error', 'fractal_dimension_se': 'fractal_dimension_error',
                'radius_worst': 'worst_radius', 'texture_worst': 'worst_texture',
                'perimeter_worst': 'worst_perimeter', 'area_worst': 'worst_area',
                'smoothness_worst': 'worst_smoothness', 'compactness_worst': 'worst_compactness',
                'concavity_worst': 'worst_concavity', 'concave points_worst': 'worst_concave_points',
                'symmetry_worst': 'worst_symmetry', 'fractal_dimension_worst': 'worst_fractal_dimension',
            }
            # Try to rename if kaggle columns present
            renamed = False
            for kg, std in kaggle_to_std.items():
                if kg in df.columns and std not in df.columns:
                    df[std] = df[kg]
                    renamed = True
            missing = [c for c in FEATURE_ORDER if c not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Missing columns: {missing}. Required: {FEATURE_ORDER}")

        X_raw = df[FEATURE_ORDER].values
        if bundle["uses_scaling"]:
            X_pred = bundle["scaler"].transform(X_raw)
        else:
            X_pred = X_raw

        probs = bundle["model"].predict_proba(X_pred)
        threshold = bundle["threshold"]
        results = []
        for i, p in enumerate(probs):
            prob_m = float(p[0])
            prob_b = float(p[1])
            pred = "Benign" if prob_b >= threshold else "Malignant"
            results.append({
                "row": i,
                "prediction": pred,
                "prob_malignant": round(prob_m,4),
                "prob_benign": round(prob_b,4),
                "risk": "High" if prob_m>=0.75 else "Moderate" if prob_m>=0.4 else "Low"
            })
        
        summary = {
            "total": len(results),
            "malignant": sum(1 for r in results if r["prediction"]=="Malignant"),
            "benign": sum(1 for r in results if r["prediction"]=="Benign"),
        }

        return {"summary": summary, "predictions": results}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")
