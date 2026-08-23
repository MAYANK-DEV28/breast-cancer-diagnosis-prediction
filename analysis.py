"""
analysis.py
-----------
Exploratory data analysis and feature engineering for the breast cancer
diagnostic dataset. Produces the PNG charts saved under /visualizations
and a feature-engineered CSV under /data/processed.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = ROOT / "data" / "processed" / "breast_cancer_clean.csv"
FEATURED_PATH = ROOT / "data" / "processed" / "breast_cancer_features.csv"
VIZ_DIR = ROOT / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)


def load_clean():
    return pd.read_csv(PROCESSED_PATH)


def run_eda(df: pd.DataFrame):
    # 1. Class balance bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    df["diagnosis"].value_counts().plot(kind="bar", color=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title("Class balance: benign vs malignant")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Number of patients")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "01_class_balance.png", dpi=150)
    plt.close(fig)

    # 2. Distribution of mean radius by diagnosis
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x="mean radius", hue="diagnosis", kde=True, ax=ax, element="step")
    ax.set_title("Distribution of mean radius by diagnosis")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "02_mean_radius_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Box plots comparing a few key features across diagnosis
    key_features = ["mean radius", "mean texture", "mean concavity", "mean smoothness"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, feat in enumerate(key_features):
        sns.boxplot(data=df, x="diagnosis", y=feat, ax=axes[i], hue="diagnosis", legend=False)
        axes[i].set_title(feat)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "03_boxplots_key_features.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap of the "mean" features
    mean_cols = [c for c in df.columns if c.startswith("mean ")]
    corr = df[mean_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Correlation heatmap: mean-value features")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Scatter: mean radius vs mean concave points, colored by diagnosis
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(data=df, x="mean radius", y="mean concave points", hue="diagnosis", alpha=0.7, ax=ax)
    ax.set_title("Mean radius vs mean concave points")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "05_scatter_radius_vs_concave_points.png", dpi=150)
    plt.close(fig)

    # Print the numeric findings that back the charts
    print("Top 5 features most correlated with each other (|r| excluding self):")
    corr_pairs = corr.abs().unstack().sort_values(ascending=False)
    corr_pairs = corr_pairs[corr_pairs < 1.0]
    print(corr_pairs.head(5))

    print("\nMean radius by diagnosis:")
    print(df.groupby("diagnosis", observed=True)["mean radius"].describe()[["mean", "std", "min", "max"]])


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a small number of clinically meaningful derived features."""
    df_feat = df.copy()

    # Worst-to-mean ratio: how much a tumor's most extreme region deviates
    # from its average region - a large ratio can indicate irregular growth.
    df_feat["radius_worst_to_mean_ratio"] = df_feat["worst radius"] / df_feat["mean radius"]
    df_feat["area_worst_to_mean_ratio"] = df_feat["worst area"] / df_feat["mean area"]

    # Shape irregularity index: concavity and concave points both describe
    # how irregular the tumor boundary is - combining them into one score
    # gives a single "boundary irregularity" indicator.
    df_feat["boundary_irregularity"] = df_feat["mean concavity"] + df_feat["mean concave points"]

    # Compactness-to-smoothness ratio: relates the tumor's density of shape
    # variation to its surface smoothness.
    df_feat["compactness_smoothness_ratio"] = df_feat["mean compactness"] / df_feat["mean smoothness"]

    print("Engineered features added:", [
        "radius_worst_to_mean_ratio", "area_worst_to_mean_ratio",
        "boundary_irregularity", "compactness_smoothness_ratio"
    ])
    print(df_feat[[
        "radius_worst_to_mean_ratio", "area_worst_to_mean_ratio",
        "boundary_irregularity", "compactness_smoothness_ratio"
    ]].describe().T[["mean", "std", "min", "max"]])

    return df_feat


def main():
    df = load_clean()
    run_eda(df)
    df_feat = engineer_features(df)
    FEATURED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_csv(FEATURED_PATH, index=False)
    print(f"\nSaved feature-engineered data to {FEATURED_PATH} -> shape {df_feat.shape}")
    return df_feat


if __name__ == "__main__":
    main()
