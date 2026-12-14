# CM2604 Machine Learning Coursework â€“ Telco Customer Churn

Binary classification of customer churn using KNN, Logistic Regression and Random Forest (scikit-learn).

## Project Overview
This repository contains the implementation and experimental artifacts for **CM2604 Part 01 (Individual Assignment)**, addressing a supervised binary classification problem to predict telecommunications customer churn (`Yes` / `No`) using the public **Telco Customer Churn** dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).

The pipeline encompasses:
1. **Exploratory Data Analysis (EDA):** Visual and statistical investigation of class imbalance, numerical feature distributions, categorical churn rates, feature correlations, and tenure vs. monthly charge relationships.
2. **Data Preprocessing & Feature Engineering:** Handling missing/blank values in `TotalCharges`, encoding categorical variables, scaling numerical features, and splitting data with stratification to preserve class ratios.
3. **Model Implementation & Hyperparameter Tuning:** Training, cross-validating, and tuning three classification algorithms:
   - **K-Nearest Neighbors (KNN)**
   - **Logistic Regression**
   - **Random Forest**
4. **Model Evaluation & AI Ethics Analysis:** Comparative evaluation across accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, feature importance, and subgroup fairness auditing.

## Run

```bash
pip install -r requirements.txt
python churn_classification.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Takes about 2â€“3 minutes. Outputs:
- `figures/` â€“ EDA plots, confusion matrices, ROC curves, F1 comparison, feature importance
- `results/` â€“ test-set metrics (`results.csv`), best hyperparameters, fairness check
- `run_log.txt` â€“ console output of the last run

Dataset: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
