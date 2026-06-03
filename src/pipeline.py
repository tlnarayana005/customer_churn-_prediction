"""End-to-end pipeline: load data, preprocess, train, evaluate, and save model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

from data_loader import load_telco_data, clean_telco_data
from features import encode_features, scale_numeric_features, create_derived_features


def build_and_train(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    df = df.copy()

    if "ChurnFlag" not in df.columns and "Churn" in df.columns:
        df["ChurnFlag"] = df["Churn"].map({"Yes": 1, "No": 0})

    df = create_derived_features(df)

    target = "ChurnFlag"
    if target not in df.columns:
        raise ValueError("Target column 'ChurnFlag' not found after preprocessing")

    X = df.drop(columns=[target])
    y = df[target]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

    X_enc, encoder = (X, None)
    if categorical_cols:
        X_enc, encoder = encode_features(X, categorical_cols, drop_first=True)

    scaler = None
    if numeric_cols:
        X_enc, scaler = scale_numeric_features(X_enc, numeric_cols)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_enc, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        # Fallback for very small datasets where stratify is not possible
        X_train, X_test, y_train, y_test = train_test_split(
            X_enc, y, test_size=test_size, random_state=random_state
        )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs) if probs is not None else None,
        "classification_report": classification_report(y_test, preds, output_dict=True),
    }

    return model, encoder, scaler, metrics, X_enc.columns.tolist()


def main():
    parser = argparse.ArgumentParser(description="Train churn prediction model")
    parser.add_argument("--data", type=str, required=True, help="Path to telco CSV file")
    parser.add_argument("--out", type=str, default="models/churn_model.joblib", help="Output path for saved model bundle")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = load_telco_data(args.data)
    df = clean_telco_data(df)

    model, encoder, scaler, metrics, feature_columns = build_and_train(df, test_size=args.test_size, random_state=args.random_state)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model,
        "encoder": encoder,
        "scaler": scaler,
        "feature_columns": feature_columns,
    }

    joblib.dump(bundle, out_path)

    print("Training complete. Metrics:")
    for k, v in metrics.items():
        print(f"- {k}: {v}")
    print(f"Saved model bundle to: {out_path}")


if __name__ == "__main__":
    main()
