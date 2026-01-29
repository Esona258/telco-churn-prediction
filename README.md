# Telco Customer Churn Prediction

## Overview
This project predicts whether a customer is likely to churn using the Telco Customer Churn dataset.  
The goal is to build a reliable churn classifier and translate the model outputs into actionable business insights.

## Dataset
Telco Customer Churn dataset (CSV stored in `data/`).

## Approach
- Data cleaning (including conversion + imputation of `TotalCharges`)
- One-hot encoding for categorical features
- Train/test split with stratification due to class imbalance
- Baseline model: Logistic Regression
- Final model: Random Forest
- Threshold tuning to align predictions with retention business goals

## Results (Test Set)
### Model Performance
- **Logistic Regression**: ROC-AUC ≈ **0.84** (strong, interpretable baseline)
- **Random Forest**: ROC-AUC ≈ **0.84** (better class balance + feature importance)

Because the dataset is imbalanced, **ROC-AUC** was used as the primary evaluation metric.

### Threshold Selection
Instead of using the default 0.5 threshold, a threshold sweep was performed to evaluate precision–recall trade-offs.

- Selected threshold: **0.40**
- At threshold 0.40 (Random Forest): **precision ≈ 0.51**, **recall ≈ 0.83**, **F1 ≈ 0.63**

This prioritizes identifying at-risk customers, which is appropriate for retention use cases where missing a churner is more costly than a false positive.

## Key Business Insights
Top churn drivers from Random Forest feature importance:
- **Tenure**: newer customers are significantly more likely to churn.
- **MonthlyCharges / TotalCharges**: pricing and accumulated value strongly influence churn risk.
- **Contract length (1–2 year)**: strongly reduces churn risk.
- **Fiber optic** and **Electronic check**: associated with higher churn, likely due to pricing sensitivity or customer expectations.
- **OnlineSecurity** and **TechSupport**: value-added services reduce churn by increasing customer stickiness.

These findings suggest that early-life retention programs, contract incentives, and targeted pricing strategies could reduce churn.

## Project Structure
- `notebooks/01_eda.ipynb` – exploration + cleaning + baseline model
- `notebooks/02_modeling.ipynb` – Random Forest + feature importance + threshold tuning
- `models/` – saved model and chosen threshold
- `data/` – dataset CSV

## How to Run
1. Create and activate a virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
3. Run notebooks in order:
 - notebooks/01_eda.ipynb
 - notebooks/02_modeling.ipynb