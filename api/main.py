# api/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from joblib import load
import librosa
import numpy as np
from pathlib import Path
import tempfile
from fastapi.middleware.cors import CORSMiddleware

from src.config import SAMPLE_RATE, MODELS_DIR
from src.features import feature_vector

app = FastAPI(title="Music Genre Classifier")

from fastapi import FastAPI
import socket

app = FastAPI(title="Music Genre Classifier")

# ... our existing app = FastAPI(...)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # front-end origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def show_clickable_links():
    host = "127.0.0.1"
    port = 8000
    # These will be clickable in VS Code’s terminal
    print(f"Docs:    http://{host}:{port}/docs")
    print(f"Health:  http://{host}:{port}/health")
    print(f"Predict: http://{host}:{port}/predict")


# Lazy load global model/encoder once
model = None
le = None

def ensure_loaded():
    global model, le
    if model is None or le is None:
        model = load(MODELS_DIR / "best_model.joblib")
        le = load(MODELS_DIR / "label_encoder.joblib")

@app.get("/health")
def health():
    return {"status": "ok"}

import json

@app.get("/metrics")
def get_metrics():
    metrics_path = MODELS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        return JSONResponse(metrics)
    else:
        return JSONResponse({"error": "No metrics found. Train the model first."}, status_code=404)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        ensure_loaded()
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = Path(tmp.name)

        # Load audio
        y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)

        # Extract core ML features for genre classification
        x = feature_vector(y, sr).reshape(1, -1)
        pred_idx = model.predict(x)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        conf = None
        if hasattr(model, "predict_proba"):
            conf = float(model.predict_proba(x)[0].max())

        # Extract extended analysis
        from src.features import analyze_audio
        analysis = analyze_audio(y, sr)

        result = {
            "genre": pred_label,
            "confidence": conf,
            **analysis
        }
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
