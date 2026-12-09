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
                "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Dependents", "gender"]
    for ax, col in zip(axes.ravel(), cat_cols):
        rate = (df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean())
                .sort_values(ascending=False))
        ax.set_title(f"Churn rate by {col}"); ax.set_ylabel("Churn rate"); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        print(f"\nChurn rate by {col}:\n", rate.round(3))
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_churn_rate_categorical.png", dpi=120); plt.close()

    # Correlation heatmap of numeric features + target
    corr_df = df[num_cols].copy()
    corr_df["Churn"] = (df["Churn"] == "Yes").astype(int)
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation matrix")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/04_correlation.png", dpi=120); plt.close()
    print("\nCorrelation:\n", corr_df.corr().round(2))

    # Tenure vs monthly charges
    sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn",
    plt.title("Tenure vs MonthlyCharges")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/05_tenure_vs_monthly.png", dpi=120); plt.close()


# ----------------------------------------------------------------------------
# 3. Preprocessing / feature engineering
# ----------------------------------------------------------------------------
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def prepare_features(df):
    df = df.copy()
    # Engineered feature: number of add-on services the customer subscribes to
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1) + \
                        (df["InternetService"] != "No").astype(int)
    y = (df.pop("Churn") == "Yes").astype(int)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices"]
    cat_cols = [c for c in df.columns if c not in num_cols]
    return df, y, num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    # Scaling is required for distance-based KNN and helps LR converge;
    # one-hot encoding turns nominal categories into numeric inputs.
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
    ])


# ----------------------------------------------------------------------------
# 4. Models, tuning and evaluation
# ----------------------------------------------------------------------------
def get_models():
    """Baseline (default) estimators and hyperparameter grids."""
    return {
        "KNN": (KNeighborsClassifier(),
                {"clf__n_neighbors": [5, 11, 21, 31, 41, 51],
                 "clf__weights": ["uniform", "distance"],
                 "clf__p": [1, 2]}),
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                {"clf__C": [0.01, 0.1, 1, 10],
                                 "clf__l1_ratio": [0, 1],  # 0 = L2 (ridge), 1 = L1 (lasso)
                                 "clf__solver": ["liblinear"],
                                 "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                          {"clf__n_estimators": [200, 400],
                           "clf__max_depth": [6, 10, None],
                           "clf__min_samples_leaf": [1, 5, 10],
                           "clf__class_weight": [None, "balanced"]}),
    }


def evaluate(name, setting, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {"Model": name, "Setting": setting,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC_AUC": roc_auc_score(y_test, y_prob)}


def main(data_path):
    os.makedirs(RES_DIR, exist_ok=True)
    df = load_data(data_path)
    eda(df)

    X, y, num_cols, cat_cols = prepare_features(df)
    # Stratified split keeps the 73/27 class ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, tuned_models, best_params = [], {}, {}

    for name, (estimator, grid) in get_models().items():
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", estimator)])

        # Setting 1: default hyperparameters
        pipe.fit(X_train, y_train)
        results.append(evaluate(name, "Baseline (default)", pipe, X_test, y_test))

        # Setting 2: GridSearchCV, optimising F1 (minority class focus)
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        print(f"\n{name} best params: {search.best_params_}  CV F1={search.best_score_:.3f}")
        best_params[name] = {**search.best_params_, "cv_f1": round(search.best_score_, 4)}
        tuned_models[name] = search.best_estimator_
        results.append(evaluate(name, "Tuned (GridSearchCV)", search.best_estimator_, X_test, y_test))

    res = pd.DataFrame(results).round(4)
    res.to_csv(f"{RES_DIR}/results.csv", index=False)
    pd.DataFrame(best_params).T.to_csv(f"{RES_DIR}/best_params.csv")
    print("\n", res.to_string(index=False))

    # Confusion matrices for tuned models
    for ax, (name, model) in zip(axes, tuned_models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        ConfusionMatrixDisplay(cm, display_labels=["No churn", "Churn"]).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name} (tuned)")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/06_confusion_matrices.png", dpi=120); plt.close()
