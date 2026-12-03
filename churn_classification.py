"""
CM2604 Machine Learning Coursework - Telco Customer Churn
Binary classification with KNN, Logistic Regression and Random Forest.

Usage:
    python churn_classification.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv
Outputs figures to ./figures and result tables to ./results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
FIG_DIR = "figures"
RES_DIR = "results"
plt.rcParams.update({"font.size": 11})


# ----------------------------------------------------------------------------
# 1. Load and clean
# ----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    # TotalCharges is stored as text; 11 rows are blank (customers with tenure 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    print("Missing TotalCharges:", df["TotalCharges"].isna().sum())
    # A brand-new customer has not been billed yet, so total charges = 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df = df.drop(columns=["customerID"])  # identifier, no predictive value
    df = df.drop_duplicates()
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


# ----------------------------------------------------------------------------
# 2. Exploratory Data Analysis
# ----------------------------------------------------------------------------
def eda(df):
    os.makedirs(FIG_DIR, exist_ok=True)
    print("\nShape:", df.shape)
    print("\nClass distribution:\n", df["Churn"].value_counts(normalize=True).round(3))
    print("\nNumeric summary:\n", df.describe().round(2))

    # Class distribution
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Class distribution")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_class_distribution.png", dpi=120); plt.close()

    # Numeric features by churn
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    for ax, col in zip(axes, num_cols):
        sns.histplot(data=df, x=col, hue="Churn", kde=True, stat="density",
        ax.set_title(f"{col} by churn")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_numeric_distributions.png", dpi=120); plt.close()

    # Churn rate by key categorical features
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
