"""Task 2: Leak-free data cleaning and preprocessing pipeline."""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def clean_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize raw customer records into model-ready feature columns.

    Performs only stateless row-level cleaning (no statistics computed across rows,
    so applying it before train/test split introduces zero data leakage).
    """
    cleaned = pd.DataFrame(index=df.index)

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            cleaned[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            cleaned[col] = np.nan

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            series = df[col].where(df[col].notna(), np.nan)
            cleaned[col] = series.apply(
                lambda val: np.nan if pd.isna(val) or str(val).strip() == "" else str(val).strip()
            ).astype(object)
        else:
            cleaned[col] = np.nan

    return cleaned


def load_and_clean_dataset(data_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the Telco CSV, clean raw formatting, and return (X, y)."""
    raw_df = pd.read_csv(data_path)

    if TARGET_COLUMN not in raw_df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")

    y = raw_df[TARGET_COLUMN].astype(str).str.strip().map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Target column 'Churn' contains unexpected values outside 'Yes'/'No'.")

    X = clean_features_dataframe(raw_df.drop(columns=[c for c in (ID_COLUMN, TARGET_COLUMN) if c in raw_df.columns]))
    return X, y.astype(int)


def customer_dict_to_dataframe(customer: dict[str, Any]) -> pd.DataFrame:
    """Convert a single customer dictionary into a 1-row feature DataFrame."""
    if not isinstance(customer, dict):
        raise ValueError("customer must be a dictionary of feature values.")
    single_df = pd.DataFrame([customer])
    return clean_features_dataframe(single_df)


def build_preprocessor() -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer that fits all imputers, scalers,
    and one-hot encoders strictly on training data inside a Pipeline.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )
