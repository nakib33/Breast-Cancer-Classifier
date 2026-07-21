#!/bin/bash
# Quick run script
echo "1. Downloading data from Kaggle..."
python downloaddata.py

echo "2. Training models..."
python train.py

echo "3. Starting FastAPI server..."
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
