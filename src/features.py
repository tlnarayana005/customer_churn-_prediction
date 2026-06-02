"""Feature engineering utilities for the churn prediction project."""

from __future__ import annotations

from typing import Tuple
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def encode_features(df: pd.DataFrame, categorical_cols: list[str], drop_first: bool = True) -> Tuple[pd.DataFrame, OneHotEncoder]:
    """Encode categorical features using one-hot encoding."""
    df = df.copy()
    encoder = OneHotEncoder(drop="first" if drop_first else None, sparse_output=False, dtype=int)
    encoded_array = encoder.fit_transform(df[categorical_cols])
    encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out(categorical_cols), index=df.index)
    df = df.drop(columns=categorical_cols)
    df = pd.concat([df, encoded_df], axis=1)
    return df, encoder


def scale_numeric_features(df: pd.DataFrame, numeric_cols: list[str]) -> Tuple[pd.DataFrame, StandardScaler]:
    """Scale numeric features using standard scaling."""
    df = df.copy()
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df, scaler


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate derived features for churn prediction."""
    df = df.copy()
    if "MonthlyCharges" in df.columns and "TotalCharges" in df.columns:
        df["AvgChargePerMonth"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
    if "Contract" in df.columns:
        df["IsMonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
    if "PaymentMethod" in df.columns:
        df["AutoPay"] = df["PaymentMethod"].apply(lambda x: 1 if "automatic" in str(x).lower() else 0)
    return df


def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Detect and return outlier mask from numeric columns using the IQR method."""
    outlier_mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask |= (df[col] < lower) | (df[col] > upper)
    return df[outlier_mask]
