"""
src/data_preprocessing.py
--------------------------
Handles data loading, cleaning, scikit-learn preprocessing pipeline construction,
and reproducible train/test splitting.
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def load_raw_data(filepath: str = os.path.join("data", "raw", "credit_risk_dataset.csv")) -> pd.DataFrame:
    """Load raw dataset from CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raw data file not found at {filepath}. Please run download_data.py first.")
    df = pd.read_csv(filepath)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset:
    - Remove duplicate records
    - Filter out impossible/extreme outliers (e.g. age > 100, employment length > 60)
    """
    df_clean = df.copy()
    
    # 1. Deduplicate
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    dedup_rows = len(df_clean)
    if initial_rows - dedup_rows > 0:
        print(f"Removed {initial_rows - dedup_rows} duplicate records.")
        
    # 2. Filter age outliers
    df_clean = df_clean[df_clean["person_age"] <= 100]
    
    # 3. Filter employment length outliers
    df_clean = df_clean[(df_clean["person_emp_length"].isna()) | (df_clean["person_emp_length"] <= 60)]
    
    return df_clean.reset_index(drop=True)


def get_column_types(df: pd.DataFrame, target_col: str = "loan_status") -> Tuple[List[str], List[str]]:
    """Identify numerical and categorical column names excluding target."""
    feature_cols = [c for c in df.columns if c != target_col]
    
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()
    
    return num_cols, cat_cols


def build_preprocessing_pipeline(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """
    Construct scikit-learn ColumnTransformer for preprocessing:
    - Numerical: Median Imputation -> Standard Scaling
    - Categorical: Mode Imputation -> One-Hot Encoding
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols)
        ]
    )
    
    return preprocessor


def get_train_test_splits(
    df: pd.DataFrame,
    target_col: str = "loan_status",
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split to preserve target class ratio."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test
