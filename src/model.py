import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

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

def get_model_artifacts():
    engine = create_engine(DB_URL)
    df = pd.read_sql(
        f"SELECT {', '.join(FEATURES + ['defaulted'])} FROM tcs_fee_records",
        engine
    )

    X = df[FEATURES].copy()
    y = df["defaulted"].copy()

    X["discount_type"] = X["discount_type"].fillna("None")
    X["days_to_first_payment"] = X["days_to_first_payment"].fillna(999)

    le = LabelEncoder()
    for col in CATEGORICAL:
        X[col] = le.fit_transform(X[col].astype(str))

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES)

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
