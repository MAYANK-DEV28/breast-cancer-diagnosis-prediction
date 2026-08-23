"""
data_cleaning.py
-----------------
Loads the Breast Cancer Wisconsin (Diagnostic) dataset, saves the raw version,
runs data-quality checks, and writes a cleaned/processed CSV.

Dataset source: UCI Machine Learning Repository, distributed via
scikit-learn's `sklearn.datasets.load_breast_cancer`.
Original creators: Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian
(University of Wisconsin). Features are computed from digitized images of a
fine needle aspirate (FNA) of a breast mass and describe characteristics of
the cell nuclei present in the image. There is no personally identifiable
information in this dataset - every row is an anonymized set of numeric
measurements plus a diagnosis label.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "breast_cancer_raw.csv"
PROCESSED_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "breast_cancer_clean.csv"


def load_raw_data() -> pd.DataFrame:
    """Load the dataset from scikit-learn and save an untouched raw copy."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    # target: 0 = malignant, 1 = benign (per sklearn's encoding)
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    df = df.drop(columns=["target"])
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    return df


def inspect_data(df: pd.DataFrame) -> None:
    print("Shape:", df.shape)
    print("\nColumn dtypes:\n", df.dtypes.value_counts())
    print("\nMissing values per column (top 5):")
    print(df.isnull().sum().sort_values(ascending=False).head())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nClass balance:\n", df["diagnosis"].value_counts())
    print("\nDescriptive stats for a few core features:")
    print(df[["mean radius", "mean texture", "mean area", "mean smoothness"]].describe().T)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply justified cleaning steps."""
    df_clean = df.copy()

    # 1. Duplicate handling
    n_dupes = df_clean.duplicated().sum()
    if n_dupes > 0:
        df_clean = df_clean.drop_duplicates()

    # 2. Missing-value handling
    # This dataset is fully populated by construction (no missing values),
    # but we still run the check so the pipeline is safe on similar data.
    missing_before = df_clean.isnull().sum().sum()
    if missing_before > 0:
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())

    # 3. Invalid-value handling: all measurements should be strictly positive
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    invalid_mask = (df_clean[numeric_cols] < 0).any(axis=1)
    n_invalid = invalid_mask.sum()
    if n_invalid > 0:
        df_clean = df_clean[~invalid_mask]

    # 4. Data-type correction
    df_clean["diagnosis"] = df_clean["diagnosis"].astype("category")

    # 5. Outlier investigation (documented, not deleted)
    # We flag but do NOT remove outliers - in a medical dataset, extreme
    # measurements often correspond to genuinely aggressive tumors and are
    # exactly the cases a model needs to learn from.
    q1 = df_clean["mean area"].quantile(0.25)
    q3 = df_clean["mean area"].quantile(0.75)
    iqr = q3 - q1
    outlier_mask = (df_clean["mean area"] < q1 - 1.5 * iqr) | (df_clean["mean area"] > q3 + 1.5 * iqr)
    print(f"Duplicates removed: {n_dupes}")
    print(f"Missing values imputed: {missing_before}")
    print(f"Invalid (negative) rows removed: {n_invalid}")
    print(f"Outlier rows flagged on 'mean area' (kept, not removed): {outlier_mask.sum()}")

    return df_clean


def main():
    df = load_raw_data()
    inspect_data(df)
    df_clean = clean_data(df)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_PATH, index=False)
    print(f"\nSaved cleaned data to {PROCESSED_PATH} -> shape {df_clean.shape}")
    return df_clean


if __name__ == "__main__":
    main()
