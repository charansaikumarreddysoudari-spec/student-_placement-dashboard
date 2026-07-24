"""
train_model.py
---------------
Loads the placement dataset, preprocesses it, trains a RandomForest
classifier, evaluates it, and persists everything the Streamlit app
needs at inference time:

  models/model.pkl        -> trained RandomForestClassifier
  models/preprocessor.pkl -> PreprocessArtifacts (scaler + column order)
  models/metrics.pkl      -> dict of accuracy, confusion matrix, report,
                              feature importances, test set predictions
                              (so the dashboard doesn't need to retrain
                              or recompute anything at runtime)
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from preprocessing import fit_transform  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "placement_data.csv"
MODELS_DIR = ROOT / "models"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python src/generate_data.py` first, "
            "or place a real dataset with the same column schema there."
        )

    df = pd.read_csv(DATA_PATH)
    X, y, artifacts = fit_transform(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )

    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test ROC-AUC  : {auc:.4f}")
    print("Confusion Matrix:\n", cm)
    print("\nTop features:\n", importances.head(8))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.pkl")
    joblib.dump(artifacts, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(
        {
            "accuracy": acc,
            "roc_auc": auc,
            "confusion_matrix": cm,
            "classification_report": report,
            "feature_importances": importances,
            "y_test": np.array(y_test),
            "y_pred": y_pred,
            "y_proba": y_proba,
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        MODELS_DIR / "metrics.pkl",
    )
    print(f"\nSaved model, preprocessor, and metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
