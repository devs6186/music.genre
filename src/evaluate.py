# src/evaluate.py
import pandas as pd
import numpy as np
from joblib import load
from sklearn.metrics import classification_report, confusion_matrix
from .config import DATA_PROCESSED, MODELS_DIR
from .train import load_features
from sklearn.preprocessing import LabelEncoder

def evaluate():
    X, y = load_features()
    le = load(MODELS_DIR / "label_encoder.joblib")
    model = load(MODELS_DIR / "best_model.joblib")
    y_enc = le.transform(y)
    y_pred = model.predict(X)
    print(classification_report(y_enc, y_pred, target_names=le.classes_))
    print(confusion_matrix(y_enc, y_pred))

if __name__ == "__main__":
    evaluate()
