"""Data loading and cleaning utilities for the churn prediction project."""

from __future__ import annotations

import pandas as pd


def load_telco_data(path: str) -> pd.DataFrame:
    """Load the Telco Customer Churn dataset from a CSV path."""
    df = pd.read_csv(path)
    return df


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Telco customer churn dataset.

    Steps:
    - Standardize column names.
    - Convert TotalCharges to numeric.
    - Impute or drop missing values.
    - Remove duplicate rows.
    - Create binary flags for target and service features.
    """
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df = df.drop_duplicates(subset=["customerID"], keep="first")

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    if "Churn" in df.columns:
        df["ChurnFlag"] = df["Churn"].map({"Yes": 1, "No": 0})

    missing_cols = df.columns[df.isna().any()].tolist()
    if missing_cols:
        df = df.dropna().reset_index(drop=True)

    return df


def summarize_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary containing column types, missing values, and unique counts."""
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "unique_values": df.nunique(dropna=False),
        }
    )
    summary = summary.sort_values(by=["missing_count", "unique_values"], ascending=[False, True])
    return summary
