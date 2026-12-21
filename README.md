# Ames Housing Price Prediction

Regression project predicting residential `SalePrice` from the Ames Housing dataset, refactored from a predictive modeling class assignment into a leakage-safe `scikit-learn` workflow.

## Overview
- **Task:** Supervised regression on `SalePrice`
- **Core workflow:** Feature engineering, train/test split, `ColumnTransformer` + `Pipeline` preprocessing, 5-fold CV for KNN `k`, and benchmark comparisons against a mean baseline
- **Top model:** `Lasso (alpha=50)` — **18,334.72 RMSE**, **0.9363 R²**

## Data & Preprocessing
- Dropped `Order`, `PID`, and columns with >50% missing values.
- Filtered out homes with `Gr.Liv.Area > 4000` sq ft.
- Engineered `Total.SF`, `Total.Baths`, `House.Age`, and `Remod.Age`, then removed redundant raw sub-columns.
- Split into train/test first, then fit median numeric imputation + `StandardScaler` and constant (`"None"`) + `OneHotEncoder` strictly inside training folds via `Pipeline`.
- Tuned KNN `k` (`k=11`) using 5-fold cross-validation on the training set only.

## Results (Holdout Test Set)

| Model | RMSE | R² |
| --- | ---: | ---: |
| Null Model (Mean) | 72,916.48 | -0.0077 |
| Decision Tree (max_depth=8) | 32,098.10 | 0.8047 |
| KNN Regressor (k=11, CV-tuned) | 25,684.38 | 0.8750 |
| Random Forest (n_estimators=100) | 21,712.68 | 0.9106 |
| MLP Regressor | 20,545.21 | 0.9200 |
| Linear Regression | 20,590.11 | 0.9196 |
| **Lasso (alpha=50)** | **18,334.72** | **0.9363** |
