# src/infer.py
from pathlib import Path
import numpy as np
import librosa
from joblib import load
from .config import MODELS_DIR, SAMPLE_RATE
from .features import feature_vector

def predict_file(audio_path: str):
    model = load(MODELS_DIR / "best_model.joblib")
    le = load(MODELS_DIR / "label_encoder.joblib")
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    x = feature_vector(y, sr).reshape(1, -1)
    pred_idx = model.predict(x)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)[0].max()
    label = le.inverse_transform([pred_idx])[0]
    return label, float(proba) if proba is not None else None

if __name__ == "__main__":
    import sys
    audio = sys.argv[1]
    label, p = predict_file(audio)
    print(f"Predicted: {label} | confidence: {p}")
