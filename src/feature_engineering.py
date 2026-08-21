"""
src/feature_engineering.py
---------------------------
Custom Scikit-Learn Transformer for Financial Feature Engineering.
Calculates domain-specific credit scoring indicators and financial ratios.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class FinancialFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Scikit-Learn Transformer that creates financial domain features:
    - income_to_loan_ratio
    - loan_to_income_ratio
    - interest_burden_ratio
    - est_monthly_payment_ratio
    - emp_to_age_ratio
    - cred_hist_to_age_ratio
    - prior_default_flag
    """
    
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # Ensure DataFrame copy to prevent setting-with-copy warnings
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            raise TypeError("Input to FinancialFeatureExtractor must be a pandas DataFrame.")
            
        # 1. Income to Loan ratio
        df["income_to_loan_ratio"] = df["person_income"] / (df["loan_amnt"] + 1.0)
        
        # 2. Loan to Income ratio
        df["loan_to_income_ratio"] = df["loan_amnt"] / (df["person_income"] + 1.0)
        
        # 3. Estimated Interest Burden Ratio
        # Handle potential missing loan_int_rate gracefully (result in NaN to be imputed)
        df["interest_burden_ratio"] = (df["loan_amnt"] * (df["loan_int_rate"].fillna(df["loan_int_rate"].median()) / 100.0)) / (df["person_income"] + 1.0)
        
        # 4. Estimated Monthly Payment to Monthly Income Ratio
        est_monthly_payment = df["loan_amnt"] * (1.0 + df["loan_int_rate"].fillna(df["loan_int_rate"].median()) / 100.0) / 12.0
        monthly_income = df["person_income"] / 12.0 + 1.0
        df["est_monthly_payment_ratio"] = est_monthly_payment / monthly_income
        
        # 5. Employment length to Age ratio
        df["emp_to_age_ratio"] = df["person_emp_length"] / (df["person_age"] + 1.0)
        
        # 6. Credit History length to Age ratio
        df["cred_hist_to_age_ratio"] = df["cb_person_cred_hist_length"] / (df["person_age"] + 1.0)
        
        # 7. Prior Default Flag (Numeric binary)
        if "cb_person_default_on_file" in df.columns:
            df["prior_default_flag"] = (df["cb_person_default_on_file"].astype(str).str.upper() == "Y").astype(int)
            
        return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Helper function to engineer features on a DataFrame."""
    extractor = FinancialFeatureExtractor()
    return extractor.transform(df)
