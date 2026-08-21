"""
tests/test_pipeline.py
----------------------
Automated test suite verifying dataset loading, feature engineering,
preprocessing pipeline, model inference, and prediction format consistency.
"""

import os
import pytest
import pandas as pd
import numpy as np

from src.data_preprocessing import load_raw_data, clean_data, get_column_types, get_train_test_splits
from src.feature_engineering import FinancialFeatureExtractor, engineer_features
from src.predict import CreditRiskPredictor


def test_raw_data_loading():
    """Verify raw dataset exists and can be loaded into DataFrame."""
    raw_path = os.path.join("data", "raw", "credit_risk_dataset.csv")
    assert os.path.exists(raw_path), "Raw data file credit_risk_dataset.csv does not exist."
    df = load_raw_data(raw_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert "loan_status" in df.columns


def test_data_cleaning():
    """Verify data cleaning removes invalid age/emp_length outliers."""
    dummy_data = pd.DataFrame({
        "person_age": [25, 120, 45],
        "person_emp_length": [3.0, 10.0, 80.0],
        "loan_status": [0, 1, 0]
    })
    df_cleaned = clean_data(dummy_data)
    assert len(df_cleaned) == 1
    assert df_cleaned.iloc[0]["person_age"] == 25


def test_feature_engineering():
    """Verify FinancialFeatureExtractor computes expected domain ratios."""
    sample = pd.DataFrame({
        "person_age": [30],
        "person_income": [60000],
        "person_emp_length": [5.0],
        "loan_amnt": [12000],
        "loan_int_rate": [10.0],
        "cb_person_default_on_file": ["N"],
        "cb_person_cred_hist_length": [6]
    })
    
    fe = FinancialFeatureExtractor()
    transformed = fe.transform(sample)
    
    assert "income_to_loan_ratio" in transformed.columns
    assert "loan_to_income_ratio" in transformed.columns
    assert "interest_burden_ratio" in transformed.columns
    assert "prior_default_flag" in transformed.columns
    
    assert np.isclose(transformed["income_to_loan_ratio"].iloc[0], 60000 / 12001.0)
    assert transformed["prior_default_flag"].iloc[0] == 0


def test_prediction_pipeline():
    """Verify model prediction wrapper returns valid risk categories and probability scores."""
    model_path = os.path.join("models", "best_model.pkl")
    assert os.path.exists(model_path), "best_model.pkl does not exist. Run src/train.py first."
    
    predictor = CreditRiskPredictor()
    applicant = {
        "person_age": 35,
        "person_income": 85000,
        "person_home_ownership": "OWN",
        "person_emp_length": 8.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "A",
        "loan_amnt": 10000,
        "loan_int_rate": 7.5,
        "loan_percent_income": 0.12,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 10
    }
    
    result = predictor.predict_single(applicant)
    
    assert "default_prediction" in result
    assert "default_probability" in result
    assert "risk_category" in result
    assert result["risk_category"] in ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
    assert 0.0 <= result["default_probability"] <= 1.0
