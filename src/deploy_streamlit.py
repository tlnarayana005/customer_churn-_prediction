"""Minimal Streamlit app to load a trained model bundle and predict churn for uploaded CSVs."""

from __future__ import annotations

import joblib
import streamlit as st

st.set_page_config(page_title="Churn Predictor", layout="wide")

st.title("Customer Churn Predictor")

model_path = st.text_input("Model bundle path", value="models/churn_model.joblib")

if st.button("Load model"):
    try:
        bundle = joblib.load(model_path)
        st.success(f"Loaded model bundle from {model_path}")
        st.session_state.bundle = bundle
    except Exception as e:
        st.error(f"Failed to load model: {e}")

uploaded = st.file_uploader("Upload CSV with customer features", type=["csv"])

if uploaded is not None and "bundle" in st.session_state:
    import pandas as pd

    df = pd.read_csv(uploaded)
    bundle = st.session_state.bundle

    encoder = bundle.get("encoder")
    scaler = bundle.get("scaler")
    model = bundle.get("model")
    feature_columns = bundle.get("feature_columns")

    # Attempt to transform input to model features
    X = df.copy()
    if encoder is not None:
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            from features import encode_features

            X, _ = encode_features(X, cat_cols, drop_first=True)

    if scaler is not None:
        num_cols = X.select_dtypes(include=["number"]).columns.tolist()
        if num_cols:
            from features import scale_numeric_features

            X, _ = scale_numeric_features(X, num_cols)

    # Align columns
    X = X.reindex(columns=feature_columns, fill_value=0)

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

    out = df.copy()
    out["pred_churn"] = preds
    if probs is not None:
        out["pred_proba"] = probs

    st.write(out)
    st.download_button("Download predictions CSV", out.to_csv(index=False), file_name="predictions.csv")
