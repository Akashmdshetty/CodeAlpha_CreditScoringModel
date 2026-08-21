"""
src/predict.py
--------------
Inference pipeline module. Loads the serialized model pipeline from models/best_model.pkl,
computes default probability scores, categorizes applicant risk levels, and extracts top risk drivers.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List

MODEL_PATH = os.path.join("models", "best_model.pkl")
METADATA_PATH = os.path.join("models", "model_metadata.json")


class CreditRiskPredictor:
    """Production inference wrapper for Credit Risk Scoring."""
    
    def __init__(self, model_path: str = MODEL_PATH, metadata_path: str = METADATA_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Run 'python -m src.train' first.")
            
        self.pipeline = joblib.load(model_path)
        
        self.metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                self.metadata = json.load(f)
                
    def predict_single(self, applicant_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict credit risk for a single applicant dict."""
        df_single = pd.DataFrame([applicant_data])
        return self.predict_batch(df_single)[0]
        
    def predict_batch(self, df_input: pd.DataFrame) -> List[Dict[str, Any]]:
        """Predict credit risk for a batch DataFrame of applicants."""
        probs = self.pipeline.predict_proba(df_input)[:, 1]
        preds = self.pipeline.predict(df_input)
        
        results = []
        for i, (pred, prob) in enumerate(zip(preds, probs)):
            if prob < 0.30:
                risk_category = "LOW RISK"
                recommendation = "Approved for Standard Credit Terms"
                badge_color = "green"
            elif prob < 0.60:
                risk_category = "MEDIUM RISK"
                recommendation = "Requires Manual Underwriting / Secondary Collateral"
                badge_color = "orange"
            else:
                risk_category = "HIGH RISK"
                recommendation = "High Default Risk - Decline or High Rate Penalty"
                badge_color = "red"
                
            results.append({
                "default_prediction": int(pred),
                "default_probability": float(np.round(prob, 4)),
                "default_probability_pct": float(np.round(prob * 100, 2)),
                "risk_category": risk_category,
                "recommendation": recommendation,
                "badge_color": badge_color
            })
            
        return results

    def get_top_risk_drivers(self, applicant_data: Dict[str, Any]) -> List[Tuple[str, str, str]]:
        """
        Analyze an applicant profile to highlight key positive/negative risk drivers.
        Returns a list of tuples: (Factor Name, Factor Impact, Business Description)
        """
        drivers = []
        
        income = applicant_data.get("person_income", 0)
        loan = applicant_data.get("loan_amnt", 0)
        loan_percent = applicant_data.get("loan_percent_income", 0.0)
        int_rate = applicant_data.get("loan_int_rate", 0.0)
        default_file = str(applicant_data.get("cb_person_default_on_file", "N")).upper()
        home = str(applicant_data.get("person_home_ownership", "RENT")).upper()
        emp_len = applicant_data.get("person_emp_length", 0)
        
        # 1. Prior Default History
        if default_file == "Y":
            drivers.append(("Historical Default Record", "HIGH RISK", "Applicant has a prior documented credit default on file."))
        else:
            drivers.append(("Clean Credit File", "LOW RISK", "No prior defaults on record."))
            
        # 2. Loan to Income Ratio
        if loan_percent > 0.35:
            drivers.append(("Elevated Loan-to-Income", "HIGH RISK", f"Loan amount is {loan_percent*100:.1f}% of annual income (> 35%)."))
        elif loan_percent < 0.20:
            drivers.append(("Healthy Loan-to-Income", "LOW RISK", f"Loan amount is only {loan_percent*100:.1f}% of annual income."))
            
        # 3. Interest Rate Tier
        if int_rate > 16.0:
            drivers.append(("High Loan Interest Rate", "HIGH RISK", f"Interest rate of {int_rate:.1f}% indicates high assigned risk tier."))
        elif int_rate < 10.0:
            drivers.append(("Low Interest Rate", "LOW RISK", f"Favorable interest rate of {int_rate:.1f}%."))
            
        # 4. Employment Stability
        if emp_len is not None and emp_len >= 5:
            drivers.append(("Strong Employment Tenure", "LOW RISK", f"{emp_len} years of documented employment stability."))
        elif emp_len is not None and emp_len < 1:
            drivers.append(("Short Employment History", "HIGH RISK", "Less than 1 year of current employment history."))
            
        # 5. Housing Status
        if home == "OWN":
            drivers.append(("Home Ownership", "LOW RISK", "Outright home ownership provides asset backing."))
        elif home == "RENT":
            drivers.append(("Rental Housing Status", "NEUTRAL", "Renting habitational property with regular monthly obligation."))
            
        return drivers
