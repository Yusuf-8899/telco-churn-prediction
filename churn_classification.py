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
CHURN_COLOURS = {"No": "#1f77b4", "Yes": "#ff7f0e"}  # blue / orange, colour-blind safe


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
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x="Churn", data=df, hue="Churn", palette=CHURN_COLOURS, legend=False)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Class distribution")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_class_distribution.png", dpi=120); plt.close()

    # Numeric features by churn
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, col in zip(axes, num_cols):
        sns.histplot(data=df, x=col, hue="Churn", kde=True, stat="density",
                     common_norm=False, ax=ax, palette=CHURN_COLOURS)
        ax.set_title(f"{col} by churn")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_numeric_distributions.png", dpi=120); plt.close()

    # Churn rate by key categorical features
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Dependents", "gender"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))
    for ax, col in zip(axes.ravel(), cat_cols):
        rate = (df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean())
                .sort_values(ascending=False))
        sns.barplot(x=rate.index, y=rate.values, ax=ax, color=CHURN_COLOURS["No"])
        ax.set_title(f"Churn rate by {col}"); ax.set_ylabel("Churn rate"); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        print(f"\nChurn rate by {col}:\n", rate.round(3))
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/03_churn_rate_categorical.png", dpi=120); plt.close()

    # Correlation heatmap of numeric features + target
    corr_df = df[num_cols].copy()
    corr_df["Churn"] = (df["Churn"] == "Yes").astype(int)
    plt.figure(figsize=(5, 4))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation matrix")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/04_correlation.png", dpi=120); plt.close()
    print("\nCorrelation:\n", corr_df.corr().round(2))

    # Tenure vs monthly charges
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn",
                    alpha=0.4, s=12, palette=CHURN_COLOURS)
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
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (name, model) in zip(axes, tuned_models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        ConfusionMatrixDisplay(cm, display_labels=["No churn", "Churn"]).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name} (tuned)")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/06_confusion_matrices.png", dpi=120); plt.close()

    # ROC curves for tuned models
    plt.figure(figsize=(6, 5))
    for name, model in tuned_models.items():
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves (tuned models)"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/07_roc_curves.png", dpi=120); plt.close()

    # Baseline vs tuned F1 comparison
    plt.figure(figsize=(7, 4))
    sns.barplot(data=res, x="Model", y="F1", hue="Setting", palette=["#aec7e8", "#1f77b4"])
    plt.ylim(0, 1); plt.title("F1-score: baseline vs tuned")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/08_f1_comparison.png", dpi=120); plt.close()

    # Random Forest feature importance
    rf = tuned_models["Random Forest"]
    feat_names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=feat_names)
    imp = imp.sort_values(ascending=False).head(15)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=imp.values, y=[n.split("__")[1] for n in imp.index], color=CHURN_COLOURS["No"])
    plt.title("Top 15 feature importances (Random Forest)")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/09_rf_feature_importance.png", dpi=120); plt.close()
    print("\nTop RF features:\n", imp.round(4))

    # Logistic Regression coefficients (interpretability)
    lr = tuned_models["Logistic Regression"]
    coefs = pd.Series(lr.named_steps["clf"].coef_[0],
                      index=[n.split("__")[1] for n in lr.named_steps["prep"].get_feature_names_out()])
    print("\nLargest LR coefficients:\n", coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10).round(3))

    # Fairness check: recall of best model across gender and senior citizen groups
    best_name = res[res.Setting.str.startswith("Tuned")].sort_values("F1", ascending=False).iloc[0]["Model"]
    pred = tuned_models[best_name].predict(X_test)
    rows = []
    for col in ["gender", "SeniorCitizen"]:
        for g in X_test[col].unique():
            m = (X_test[col] == g).values
            rows.append({"Attribute": col, "Group": g, "n": int(m.sum()),
                         "Recall": round(recall_score(y_test[m], pred[m]), 3),
                         "Precision": round(precision_score(y_test[m], pred[m]), 3)})
    fair = pd.DataFrame(rows)
    fair.to_csv(f"{RES_DIR}/fairness_{best_name.replace(' ', '_')}.csv", index=False)
    print(f"\nGroup metrics for {best_name}:\n", fair.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="WA_Fn-UseC_-Telco-Customer-Churn.csv")
    main(parser.parse_args().data)
