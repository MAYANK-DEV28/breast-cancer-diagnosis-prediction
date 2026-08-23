# Breast Cancer Diagnostic Prediction

An end-to-end data science project that predicts whether a breast mass is
**malignant** or **benign** from digitized fine needle aspirate (FNA) cell
measurements, going from raw data through cleaning, EDA, feature
engineering, modeling, and evaluation to evidence-based conclusions.

## Overview

| | |
|---|---|
| **Domain** | Healthcare (diagnostic classification) |
| **Problem type** | Binary classification |
| **Dataset** | Breast Cancer Wisconsin (Diagnostic) Data Set |
| **Source** | UCI Machine Learning Repository, via `sklearn.datasets.load_breast_cancer` |
| **Records / Features** | 569 patients × 30 numeric features |
| **Target** | `diagnosis` — malignant / benign |

## Real-World Problem

Cell nuclei from breast mass biopsies are digitized and measured (radius,
texture, perimeter, smoothness, concavity, symmetry, etc.). A reliable model
built on these measurements can act as a **decision-support signal**,
helping flag cases that warrant closer clinical review — not as a
replacement for diagnosis, but as an assistive second check.

**Research questions:**
- Which cell-measurement features differ most between malignant and benign masses?
- How correlated are the core "mean" measurements?
- Does a simple, interpretable model (Logistic Regression) hold up against a
  more complex one (Random Forest)?
- Which features drive the prediction most?

## Dataset Selection Rationale

The project brief prioritizes Retail or Finance datasets unless a healthcare
dataset can be used **ethically and without exposing sensitive personal
information**. This dataset qualifies: every row is a fully anonymized set
of numeric cell-morphology measurements — there is no patient-identifying
information of any kind. It also offers real analytical depth (30 features),
a large enough sample (569 records) for meaningful modeling, and a genuine
binary classification task with clear real-world stakes.

## Methodology

1. **Data Collection & Understanding** — loaded via scikit-learn, inspected
   shape, dtypes, missing values, duplicates, and class balance.
2. **Data Cleaning** — verified no missing values/duplicates/invalid values
   existed; documented (not deleted) 25 statistical outliers on `mean area`,
   since extreme measurements are often clinically meaningful in this domain.
3. **EDA** — class balance, distribution plots, box plots across diagnosis,
   correlation heatmap, scatter plot of the two most separating features.
4. **Feature Engineering** — 4 new features: `radius_worst_to_mean_ratio`,
   `area_worst_to_mean_ratio`, `boundary_irregularity`,
   `compactness_smoothness_ratio` — each with a stated geometric rationale.
5. **Modeling** — baseline (majority-class `DummyClassifier`), Logistic
   Regression, Random Forest. `StandardScaler` fit only on the training
   split to avoid data leakage.
6. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC on a held-out
   20% test set (stratified split).

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (majority class) | 63.2% | 0.0% | 0.0% | 0.0% | 0.500 |
| **Logistic Regression** | **97.4%** | 97.6% | **95.2%** | **96.4%** | **0.997** |
| Random Forest | 96.5% | 100.0% | 90.5% | 95.0% | 0.996 |

Logistic Regression gave the best overall balance on this run, particularly
on recall for the malignant class — the error that matters most to minimize
in this setting.

**Top predictive features** (Random Forest importance): `worst perimeter`,
`mean concave points`, `worst radius`, `worst concave points`, `worst area`.

## Key Insights

- Malignant tumors are systematically larger and more shape-irregular than
  benign ones across almost every measurement.
- `mean radius`, `mean perimeter`, and `mean area` are almost perfectly
  correlated (r > 0.98) — largely redundant information.
- A simple linear model (Logistic Regression) matched or slightly beat a
  more complex ensemble model, consistent with strong linear separability
  seen in the EDA.

## Visualizations

All charts are in [`visualizations/`](visualizations/):

1. `01_class_balance.png` — malignant vs benign counts
2. `02_mean_radius_distribution.png` — distribution by diagnosis
3. `03_boxplots_key_features.png` — feature spread across diagnosis
4. `04_correlation_heatmap.png` — correlation among mean features
5. `05_scatter_radius_vs_concave_points.png` — class separability
6. `06_roc_curves.png` — ROC curves for both models
7. `07_feature_importance.png` — top 10 Random Forest feature importances

## Limitations

- Single-source dataset (569 records) — may not generalize across
  populations, imaging equipment, or lab protocols.
- Moderate class imbalance (63% benign) — accuracy alone can mislead.
- This is a **correlational, retrospective** analysis. No claim of
  causation is made anywhere in this project — the model captures
  statistical association between measurements and diagnosis, not
  biological mechanism.

## Future Improvements

- k-fold cross-validation instead of a single train/test split.
- Hyperparameter tuning and probability calibration.
- External validation on an independent patient cohort.
- Model interpretability (e.g. SHAP values) for individual predictions.

## Project Structure

```text
real-world-data-project/
├── README.md
├── data/
│   ├── raw/breast_cancer_raw.csv
│   └── processed/breast_cancer_clean.csv, breast_cancer_features.csv, model_comparison.csv
├── notebooks/
│   └── analysis.ipynb          # full end-to-end notebook with real outputs
├── src/
│   ├── data_cleaning.py
│   ├── analysis.py             # EDA + feature engineering
│   └── modeling.py
├── visualizations/              # 7 exported charts
├── requirements.txt
├── .gitignore
└── LICENSE
```

## How to Run

```bash
git clone <your-repo-url>
cd real-world-data-project
pip install -r requirements.txt

python src/data_cleaning.py   # -> data/processed/breast_cancer_clean.csv
python src/analysis.py        # -> visualizations/01-05, data/processed/breast_cancer_features.csv
python src/modeling.py        # -> visualizations/06-07, data/processed/model_comparison.csv

# or open the full narrative version:
jupyter notebook notebooks/analysis.ipynb
```

## Technologies Used

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Jupyter.

## Skills Demonstrated

- End-to-end data science workflow (problem → data → cleaning → EDA →
  feature engineering → modeling → evaluation → storytelling)
- Data quality auditing and justified, documented cleaning decisions
- Exploratory data analysis and visualization storytelling
- Feature engineering grounded in domain rationale
- Classification modeling with a proper baseline and leakage-free pipeline
- Model evaluation using appropriate metrics for an imbalanced problem
- Clear, evidence-based, non-causal conclusions and documented limitations

## License

MIT — see [LICENSE](LICENSE).
