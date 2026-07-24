"""
preprocessing.py
-----------------
Shared preprocessing logic so training and inference (the Streamlit
app) transform raw input identically. Mismatched preprocessing
between train and serve time is the single most common source of
silent bugs in ML pipelines — this module exists specifically to
prevent that.
"""

from dataclasses import dataclass
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = [
    "CGPA",
    "Internships",
    "Projects",
    "Backlogs",
    "Communication_Skill",
    "Aptitude_Score",
    "SSC_Percentage",
    "HSC_Percentage",
]
BINARY_FEATURES = ["Extra_Curricular"]
CATEGORICAL_FEATURES = ["Branch"]
BRANCH_CATEGORIES = ["CSE", "IT", "ECE", "Mechanical", "Civil", "EEE"]
TARGET = "Placed"


@dataclass
class PreprocessArtifacts:
    scaler: StandardScaler
    feature_columns: list


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode Branch with a fixed category set so train/inference
    always produce the same columns, regardless of which branches appear
    in a given batch."""
    df = df.copy()
    df["Branch"] = pd.Categorical(df["Branch"], categories=BRANCH_CATEGORIES)
    encoded = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, prefix="Branch")
    return encoded


def fit_transform(df: pd.DataFrame):
    encoded = build_feature_frame(df)
    feature_columns = [c for c in encoded.columns if c != TARGET]

    scaler = StandardScaler()
    X = encoded[feature_columns].copy()
    X[NUMERIC_FEATURES] = scaler.fit_transform(X[NUMERIC_FEATURES])

    y = encoded[TARGET] if TARGET in encoded.columns else None
    artifacts = PreprocessArtifacts(scaler=scaler, feature_columns=feature_columns)
    return X, y, artifacts


def transform(df: pd.DataFrame, artifacts: PreprocessArtifacts) -> pd.DataFrame:
    encoded = build_feature_frame(df)
    # Ensure every expected column exists (missing branch dummies -> 0)
    for col in artifacts.feature_columns:
        if col not in encoded.columns:
            encoded[col] = 0
    X = encoded[artifacts.feature_columns].copy()
    X[NUMERIC_FEATURES] = artifacts.scaler.transform(X[NUMERIC_FEATURES])
    return X
