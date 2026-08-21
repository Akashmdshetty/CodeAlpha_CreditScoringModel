"""
app.py
------
Production Streamlit Application for Credit Scoring Model.
Features interactive credit risk prediction, model comparison dashboard,
feature explainability, and evaluation metric visualizations.
"""

import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from src.predict import CreditRiskPredictor
from src.data_preprocessing import load_raw_data

# Page Configuration
st.set_page_config(
    page_title="Credit Scoring & Risk Assessment Engine",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS
st.markdown("""
<style>
    /* Dark glassmorphic background & styling */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .risk-badge-low {
        background-color: rgba(34, 197, 94, 0.2);
        color: #4ade80;
        border: 1px solid #22c55e;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    .risk-badge-medium {
        background-color: rgba(249, 115, 22, 0.2);
        color: #fb923c;
        border: 1px solid #f97316;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    .risk-badge-high {
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    .disclaimer-box {
        background-color: rgba(51, 65, 85, 0.5);
        border-left: 4px solid #38bdf8;
        padding: 1rem;
        border-radius: 6px;
        margin-top: 2rem;
        font-size: 0.9rem;
        color: #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    """Load model predictor instance cached."""
    return CreditRiskPredictor()


@st.cache_data
def load_dataset():
    """Load cleaned raw dataset cached."""
    return load_raw_data()


def main():
    st.markdown('<div class="main-header">Credit Risk Scoring & Evaluation System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Machine Learning Creditworthiness Prediction Pipeline & Analytics Dashboard</div>', unsafe_allow_html=True)
    
    # Initialize Predictor
    try:
        predictor = load_predictor()
        metadata = predictor.metadata
    except Exception as e:
        st.error(f"Error loading trained model pipeline: {e}")
        st.info("Please run `python -m src.train` in terminal to train and save the best model.")
        return

    # Sidebar Navigation
    st.sidebar.title("💳 Navigation")
    app_mode = st.sidebar.radio(
        "Select Section",
        [
            "📊 Dashboard Overview",
            "🔮 Credit Risk Predictor",
            "📈 Model Performance & Comparison",
            "💡 Feature Insights",
            "⚠️ Safety & Disclaimer"
        ]
    )
    
    # Sidebar quick stats
    best_model_name = metadata.get("best_model_name", "XGBoost")
    best_auc = metadata.get("metrics", {}).get("ROC-AUC", 0.0)
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🏆 Active Model")
    st.sidebar.info(f"**Model:** {best_model_name}\n\n**ROC-AUC Score:** `{best_auc:.4f}`")

    # =========================================================================
    # TAB 1: DASHBOARD OVERVIEW
    # =========================================================================
    if app_mode == "📊 Dashboard Overview":
        st.markdown("### 📌 Executive Summary")
        
        # Metric Cards Grid
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">5,000</div>
                <div class="metric-label">Total Applicants</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">24.9%</div>
                <div class="metric-label">Historical Default Rate</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{best_model_name}</div>
                <div class="metric-label">Best Classifier</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{best_auc:.3f}</div>
                <div class="metric-label">Validation ROC-AUC</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        
        col_left, col_right = st.columns([1.2, 1])
        
        with col_left:
            st.markdown("#### 📖 Project Objectives & Workflow")
            st.write("""
            This machine learning project predicts individual creditworthiness using historical applicant financial records.
            The pipeline handles raw financial attributes (income, debt burden, interest rate, employment, prior defaults),
            performs automated financial feature engineering, mitigates class imbalance, and compares multiple algorithms.
            """)
            
            st.markdown("""
            - **Classification Models**: Logistic Regression, Decision Tree, Random Forest, XGBoost.
            - **Primary Business Metric**: **ROC-AUC & Recall** (minimizing False Negatives / missed defaults).
            - **Feature Engineering**: Debt-to-Income, Income-to-Loan, Interest Burden, Monthly Payment Ratio, Tenure Ratios.
            """)
            
        with col_right:
            df = load_dataset()
            st.markdown("#### 📊 Target Distribution (Loan Status)")
            fig_target = px.pie(
                df, names="loan_status", title="Class Ratio: Non-Default (0) vs Default (1)",
                color_discrete_sequence=["#38bdf8", "#ef4444"],
                labels={0: "Non-Default (Low Risk)", 1: "Default (High Risk)"}
            )
            fig_target.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#ffffff")
            st.plotly_chart(fig_target, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🔍 Raw Dataset Sample Preview")
        st.dataframe(load_dataset().head(10), use_container_width=True)

    # =========================================================================
    # TAB 2: CREDIT RISK PREDICTOR
    # =========================================================================
    elif app_mode == "🔮 Credit Risk Predictor":
        st.markdown("### 🔮 Applicant Credit Risk Evaluation Form")
        st.write("Enter financial and demographic details to assess default risk probability.")

        with st.form("applicant_form"):
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.markdown("##### 👤 Personal Profile")
                age = st.number_input("Age (Years)", min_value=18, max_value=90, value=32)
                income = st.number_input("Annual Income ($)", min_value=5000, max_value=1000000, value=65000, step=1000)
                emp_length = st.number_input("Employment Tenure (Years)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
                home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])

            with col_b:
                st.markdown("##### 💵 Loan Details")
                loan_amnt = st.number_input("Requested Loan Amount ($)", min_value=500, max_value=100000, value=12000, step=500)
                loan_intent = st.selectbox("Loan Purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"])
                loan_grade = st.selectbox("Assigned Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
                loan_int_rate = st.number_input("Interest Rate (%)", min_value=4.0, max_value=30.0, value=11.5, step=0.1)

            with col_c:
                st.markdown("##### 📜 Credit History")
                cb_default = st.selectbox("Prior Default on File?", ["N", "Y"])
                cred_hist_len = st.number_input("Credit History Length (Years)", min_value=1, max_value=40, value=7)
                loan_percent_income = np.round(loan_amnt / max(income, 1), 2)
                st.info(f"**Calculated Loan-to-Income Ratio:** `{loan_percent_income * 100:.1f}%`")

            submit_btn = st.form_submit_button("⚡ Predict Credit Risk Score", use_container_width=True)

        if submit_btn:
            applicant = {
                "person_age": age,
                "person_income": income,
                "person_home_ownership": home_ownership,
                "person_emp_length": emp_length,
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "loan_amnt": loan_amnt,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": cb_default,
                "cb_person_cred_hist_length": cred_hist_len
            }
            
            res = predictor.predict_single(applicant)
            prob_pct = res["default_probability_pct"]
            risk_cat = res["risk_category"]
            badge_color = res["badge_color"]

            st.markdown("---")
            st.markdown("### 📊 Assessment Output & Risk Assessment")

            col_res1, col_res2 = st.columns([1, 1.2])

            with col_res1:
                st.markdown("#### Risk Tier Classification")
                if badge_color == "green":
                    st.markdown(f'<div class="risk-badge-low">🟢 {risk_cat}</div>', unsafe_allow_html=True)
                elif badge_color == "orange":
                    st.markdown(f'<div class="risk-badge-medium">🟠 {risk_cat}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="risk-badge-high">🔴 {risk_cat}</div>', unsafe_allow_html=True)

                st.write(f"**Default Probability Score:** `{prob_pct:.2f}%`")
                st.write(f"**Underwriting Recommendation:** {res['recommendation']}")

            with col_res2:
                # Gauge Chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob_pct,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Default Risk Probability (%)", 'font': {'color': "white"}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': "white"},
                        'bar': {'color': "#ef4444" if prob_pct >= 60 else "#fb923c" if prob_pct >= 30 else "#22c55e"},
                        'steps': [
                            {'range': [0, 30], 'color': "rgba(34, 197, 94, 0.2)"},
                            {'range': [30, 60], 'color': "rgba(249, 115, 22, 0.2)"},
                            {'range': [60, 100], 'color': "rgba(239, 68, 68, 0.2)"}
                        ],
                    }
                ))
                fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#ffffff", height=250)
                st.plotly_chart(fig_gauge, use_container_width=True)

            # Key Drivers Breakdown
            st.markdown("#### 💡 Risk Factor Analysis")
            drivers = predictor.get_top_risk_drivers(applicant)
            for factor, impact, desc in drivers:
                if impact == "LOW RISK":
                    st.success(f"**🟢 {factor}**: {desc}")
                elif impact == "HIGH RISK":
                    st.error(f"**🔴 {factor}**: {desc}")
                else:
                    st.info(f"**⚪ {factor}**: {desc}")

    # =========================================================================
    # TAB 3: MODEL PERFORMANCE & COMPARISON
    # =========================================================================
    elif app_mode == "📈 Model Performance & Comparison":
        st.markdown("### 📈 Model Evaluation & Benchmarking")
        st.write("Comparison of classification models evaluated on identical test set splits.")

        all_results = metadata.get("all_model_results", {})
        if all_results:
            df_comp = pd.DataFrame.from_dict(all_results, orient="index")
            df_comp = df_comp[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].sort_values(by="ROC-AUC", ascending=False)
            
            st.markdown("#### 📋 Performance Metric Comparison Table")
            st.dataframe(df_comp.style.highlight_max(axis=0, color="#1e3a8a"), use_container_width=True)

        st.markdown("---")
        
        col_fig1, col_fig2 = st.columns(2)
        
        with col_fig1:
            st.markdown("#### 📉 ROC Curves Comparison")
            roc_img_path = os.path.join("reports", "figures", "roc_curves.png")
            if os.path.exists(roc_img_path):
                st.image(roc_img_path, use_column_width=True, caption="ROC Curves for Evaluated Classifiers")
            else:
                st.info("ROC Curve chart not found. Run training script to generate figures.")

        with col_fig2:
            st.markdown("#### 🎯 Best Model Confusion Matrix")
            cm_img_path = os.path.join("reports", "figures", "confusion_matrix_best.png")
            if os.path.exists(cm_img_path):
                st.image(cm_img_path, use_column_width=True, caption=f"Confusion Matrix ({best_model_name})")
            else:
                st.info("Confusion matrix chart not found.")

    # =========================================================================
    # TAB 4: FEATURE INSIGHTS
    # =========================================================================
    elif app_mode == "💡 Feature Insights":
        st.markdown("### 💡 Feature Importance & Explainability")
        st.write(f"Global feature importance scores extracted from the best classifier ({best_model_name}).")

        imp_img_path = os.path.join("reports", "figures", "feature_importance.png")
        if os.path.exists(imp_img_path):
            st.image(imp_img_path, use_column_width=True, caption="Top Feature Importances")
        else:
            st.info("Feature importance plot not found.")

        st.markdown("---")
        st.markdown("#### 📖 Key Financial Feature Drivers Explained")
        st.markdown("""
        1. **Loan-to-Income Ratio (`loan_to_income_ratio`)**: Key indicator of leverage. Applicants allocating over 35% of annual income to loan principal present higher default risk.
        2. **Interest Rate (`loan_int_rate`)**: Reflected risk premium assigned by lenders. Higher rates increase debt servicing stress.
        3. **Prior Default History (`cb_person_default_on_file`)**: Historical default behavior is the strongest predictor of future delinquency.
        4. **Housing Status (`person_home_ownership`)**: Applicants who rent property show higher default propensity compared to outright homeowners.
        5. **Employment Tenure (`person_emp_length`)**: Stability in employment correlates strongly with reliable debt repayment capability.
        """)

    # =========================================================================
    # TAB 5: SAFETY & DISCLAIMER
    # =========================================================================
    elif app_mode == "⚠️ Safety & Disclaimer":
        st.markdown("### ⚠️ Model Safety, Bias & Educational Disclaimer")
        
        st.markdown("""
        <div class="disclaimer-box">
            <h4>🚨 Mandatory Educational Disclaimer</h4>
            <p>This software application is developed exclusively as an <strong>educational machine-learning demonstration project</strong> for the CodeAlpha Internship Task 1.</p>
            <ul>
                <li><strong>Non-Commercial Purpose</strong>: This model is NOT intended for real-world automated credit underwriting, loan approvals, or financial decision-making.</li>
                <li><strong>No Legal Weight</strong>: Output probabilities and risk categories represent statistical estimates derived from historical training data and carry zero legal or financial binding.</li>
                <li><strong>Fairness & Bias Notice</strong>: Machine learning models trained on financial data can inherit historical socio-economic biases. Real-world credit systems require rigorous compliance audit, FCRA/Equal Credit Opportunity Act (ECOA) validation, and fair-lending analysis.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
