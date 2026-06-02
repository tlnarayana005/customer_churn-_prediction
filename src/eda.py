"""Exploratory Data Analysis utilities for the churn prediction project."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_churn_distribution(df: pd.DataFrame, target: str = "ChurnFlag") -> None:
    """Plot churn distribution for the binary target variable."""
    counts = df[target].value_counts().sort_index()
    labels = ["No churn", "Churn"]
    sns.barplot(x=labels, y=counts.values)
    plt.title("Churn Distribution")
    plt.ylabel("Count")
    plt.xlabel("Customer Status")
    plt.tight_layout()
    plt.show()


def plot_feature_counts(df: pd.DataFrame, categorical_features: list[str], max_cols: int = 4) -> None:
    """Plot categorical feature distributions for exploratory analysis."""
    if not categorical_features:
        return

    n_cols = min(max_cols, len(categorical_features))
    n_rows = (len(categorical_features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

    # Normalize axes to a flat list for uniform indexing
    if isinstance(axes, plt.Axes) or axes.ndim == 0:
        axes_list = [axes]
    else:
        axes_list = axes.flatten()

    for idx, feature in enumerate(categorical_features):
        ax = axes_list[idx]
        sns.countplot(data=df, x=feature, ax=ax)
        ax.set_title(feature)
        ax.tick_params(axis="x", rotation=45)

    # Remove any unused subplots
    for ax in axes_list[len(categorical_features) :]:
        try:
            fig.delaxes(ax)
        except Exception:
            pass

    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, numeric_features: list[str]) -> None:
    """Plot correlation heatmap for numerical features."""
    corr = df[numeric_features].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.show()


def plot_feature_importance(feature_names: list[str], importances: list[float], top_n: int = 15) -> None:
    """Plot model feature importances ranked by importance."""
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values(by="importance", ascending=False).head(top_n)
    sns.barplot(data=importance_df, x="importance", y="feature", palette="viridis")
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()
