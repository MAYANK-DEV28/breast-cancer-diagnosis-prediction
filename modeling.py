"""
modeling.py
-----------
Trains a baseline model plus two classifiers to predict diagnosis
(malignant vs benign) from the engineered feature set, then evaluates
and compares them.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parents[1]
FEATURED_PATH = ROOT / "data" / "processed" / "breast_cancer_features.csv"
VIZ_DIR = ROOT / "visualizations"

RANDOM_STATE = 42


def load_features():
    return pd.read_csv(FEATURED_PATH)


def prepare_data(df: pd.DataFrame):
    y = (df["diagnosis"] == "malignant").astype(int)  # 1 = malignant (positive class)
    X = df.drop(columns=["diagnosis"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # fit ONLY on train -> avoids leakage
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan,
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:10s}: {v:.4f}")
    print("Confusion matrix (rows=actual, cols=predicted) [0=benign,1=malignant]:")
    print(confusion_matrix(y_test, y_pred))
    return metrics, y_proba


def main():
    df = load_features()
    X_train, X_test, y_train, y_test, feature_names = prepare_data(df)

    results = []

    # Baseline: predicts the majority class every time
    baseline = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    baseline.fit(X_train, y_train)
    m, _ = evaluate("Baseline (majority class)", baseline, X_test, y_test)
    results.append(m)

    # Logistic Regression
    logreg = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    logreg.fit(X_train, y_train)
    m, proba_lr = evaluate("Logistic Regression", logreg, X_test, y_test)
    results.append(m)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)
    m, proba_rf = evaluate("Random Forest", rf, X_test, y_test)
    results.append(m)

    results_df = pd.DataFrame(results)
    print("\n=== Model comparison ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(ROOT / "data" / "processed" / "model_comparison.csv", index=False)

    # ROC curve plot for the two real models
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in [("Logistic Regression", proba_lr), ("Random Forest", proba_rf)]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves - malignant detection")
    ax.legend()
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "06_roc_curves.png", dpi=150)
    plt.close(fig)

    # Feature importance plot (Random Forest)
    importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(7, 5))
    importances[::-1].plot(kind="barh", ax=ax, color="#55A868")
    ax.set_title("Top 10 feature importances - Random Forest")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "07_feature_importance.png", dpi=150)
    plt.close(fig)

    print("\nTop 10 most important features (Random Forest):")
    print(importances)

    return results_df


if __name__ == "__main__":
    main()
