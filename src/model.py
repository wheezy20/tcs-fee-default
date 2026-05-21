import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score
)

load_dotenv()

DB_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:"
    f"{os.getenv('POSTGRES_PASSWORD')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB')}"
)

FEATURES = [
    "academic_year", "term", "level", "fee_amount",
    "discount_type", "has_ucmas", "siblings_enrolled",
    "is_staff_child", "post_restructuring", "first_payment_amount",
    "total_payments_made", "days_to_first_payment",
    "complied_part_payment_policy", "complied_final_payment_policy"
]

CATEGORICAL = [
    "academic_year", "term", "level", "discount_type",
    "has_ucmas", "is_staff_child", "post_restructuring",
    "complied_part_payment_policy", "complied_final_payment_policy"
]

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs"),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42),
}


def _load_and_preprocess():
    engine = create_engine(DB_URL)
    df = pd.read_sql(
        f"SELECT {', '.join(FEATURES + ['defaulted'])} FROM tcs_fee_records",
        engine
    )

    X = df[FEATURES].copy()
    y = df["defaulted"].copy()

    X["discount_type"] = X["discount_type"].fillna("None")
    # Sentinel encodes "no payment made at all" — a genuine operational signal
    # distinct from partial-pay defaulters who do have a first-payment date.
    X["days_to_first_payment"] = X["days_to_first_payment"].fillna(999)

    le = LabelEncoder()
    for col in CATEGORICAL:
        X[col] = le.fit_transform(X[col].astype(str))

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES)

    return df, X_scaled, y


def get_model_artifacts():
    """Returns artifacts for the primary logistic regression model (backward compat)."""
    df, X_scaled, y = _load_and_preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    coef_df = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": model.coef_[0]
    }).sort_values("Coefficient", ascending=True)

    return {
        "model": model,
        "df": df,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "auc": auc,
        "cm": cm,
        "coef_df": coef_df,
        "accuracy": (y_pred == y_test).mean()
    }


def get_comparison_artifacts():
    """
    Trains all models on the same 80/20 split and runs 5-fold stratified CV.
    Returns per-model metrics, ROC data, CV summary, and LR-specific extras.
    """
    df, X_scaled, y = _load_and_preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scoring = ["accuracy", "roc_auc", "f1", "recall", "precision"]

    results = []
    roc_data = {}
    cv_results = []
    lr_extras = {}

    for name, clf in MODELS.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "ROC-AUC": round(auc, 4),
            "Precision (Default)": round(prec, 4),
            "Recall (Default)": round(rec, 4),
            "F1 (Default)": round(f1, 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc}

        # 5-fold CV
        cv_res = cross_validate(clf, X_scaled, y, cv=cv, scoring=cv_scoring, n_jobs=-1)
        cv_results.append({
            "Model": name,
            "CV Accuracy (mean±std)": f"{cv_res['test_accuracy'].mean():.3f} ± {cv_res['test_accuracy'].std():.3f}",
            "CV ROC-AUC (mean±std)": f"{cv_res['test_roc_auc'].mean():.3f} ± {cv_res['test_roc_auc'].std():.3f}",
            "CV Recall (mean±std)": f"{cv_res['test_recall'].mean():.3f} ± {cv_res['test_recall'].std():.3f}",
            "CV F1 (mean±std)": f"{cv_res['test_f1'].mean():.3f} ± {cv_res['test_f1'].std():.3f}",
        })

        if name == "Logistic Regression":
            coef_df = pd.DataFrame({
                "Feature": FEATURES,
                "Coefficient": clf.coef_[0]
            }).sort_values("Coefficient", ascending=True)
            lr_extras = {
                "model": clf,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "y_test": y_test,
                "cm": cm,
                "coef_df": coef_df,
                "accuracy": acc,
                "auc": auc,
            }

        elif name in ("Random Forest", "Gradient Boosting"):
            fi_df = pd.DataFrame({
                "Feature": FEATURES,
                "Importance": clf.feature_importances_
            }).sort_values("Importance", ascending=True)
            if "feature_importance" not in lr_extras:
                lr_extras["feature_importance"] = {}
            lr_extras["feature_importance"][name] = fi_df

    comparison_df = pd.DataFrame(results).set_index("Model")
    cv_df = pd.DataFrame(cv_results).set_index("Model")

    return {
        "comparison_df": comparison_df,
        "cv_df": cv_df,
        "roc_data": roc_data,
        "lr_extras": lr_extras,
        "df": df,
        "X_test": X_test,
        "y_test": y_test,
    }
