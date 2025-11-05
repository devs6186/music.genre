# src/train.py
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from joblib import dump
import json

from .config import DATA_PROCESSED, MODELS_DIR, SEED, TEST_SIZE, VAL_SIZE
from .utils import set_seed, stratified_split
from .features import build_dataset


# ---------------------------------------------------------
# Load feature dataset
# ---------------------------------------------------------
def load_features():
    csv_path = DATA_PROCESSED / "features.csv"
    if not csv_path.exists():
        X, y = build_dataset()
        return X, y
    df = pd.read_csv(csv_path)
    y = df["label"].values
    X = df.drop(columns=["label", "path"]).values.astype(np.float32)
    return X, y


# ---------------------------------------------------------
# Build model pipelines
# ---------------------------------------------------------
def build_pipelines():
    svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma=0.01, probability=True, class_weight="balanced", random_state=SEED)
    )

    rf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_split=2,
            n_jobs=-1, random_state=SEED
        )
    )

    xgb = make_pipeline(
        StandardScaler(),
        XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            eval_metric="mlogloss"
        )
    )

    return {"svm": svm, "rf": rf, "xgb": xgb}


# ---------------------------------------------------------
# Main training routine
# ---------------------------------------------------------
def main():
    set_seed(SEED)
    X, y = load_features()

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y_enc, TEST_SIZE, VAL_SIZE, SEED
    )

    models = build_pipelines()
    results = {}
    best_name, best_model, best_val = None, None, -1

    print("🚀 Starting training for all models...\n")

    for name, pipe in models.items():
        print(f"Training {name} model...")
        pipe.fit(X_train, y_train)

        # --- Cross-validation for more robust accuracy ---
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        val_pred = pipe.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)
        results[name] = val_acc

        print(f"{name} val accuracy: {val_acc:.4f} | CV mean: {cv_scores.mean():.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_name = name
            best_model = pipe

    # Final evaluation
    test_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred, average="macro", zero_division=0)
    test_recall = recall_score(y_test, test_pred, average="macro", zero_division=0)
    test_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)

    print("\n✅ Best model:", best_name)
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Precision:      {test_precision:.4f}")
    print(f"Recall:         {test_recall:.4f}")
    print(f"F1-Score:       {test_f1:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dump(best_model, MODELS_DIR / "best_model.joblib")
    dump(le, MODELS_DIR / "label_encoder.joblib")

    # Save metrics to JSON
    metrics = {
        "model": best_name,
        "accuracy": round(float(test_acc), 4),
        "precision": round(float(test_precision), 4),
        "recall": round(float(test_recall), 4),
        "f1_score": round(float(test_f1), 4),
    }
    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"\n📊 Saved metrics to {metrics_path}")
    print("\nTraining complete ✅")


if __name__ == "__main__":
    main()
