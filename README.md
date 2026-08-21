# Credit Scoring & Risk Assessment Model
### CodeAlpha Internship — Task 1: Credit Scoring Model

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)](app.py)

An end-to-end production Machine Learning application designed to predict an individual's creditworthiness and default risk using historical financial data. The system features domain financial ratio engineering, class imbalance mitigation, multi-model benchmarking, model explainability, unit testing, and an interactive Streamlit web dashboard.

---

## 📌 Project Overview

Credit risk scoring is a critical function in banking and financial underwriting. The objective of this project is to construct a machine learning model that accurately assesses applicant default risk, helping lenders minimize non-performing loans while maintaining fair access to credit.

### Key Capabilities
- **Modular Pipeline**: Decoupled modules for data loading, preprocessing, feature extraction, model training, evaluation, and inference.
- **Financial Feature Engineering**: Automated creation of financial leverage, interest burden, and credit history ratios.
- **Multi-Model Benchmark**: Trains and compares Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers.
- **Imbalance Handling**: Uses `class_weight='balanced'` and XGBoost `scale_pos_weight` to maximize default detection recall.
- **Interactive Web Interface**: Streamlit application with applicant form inputs, instant risk tier output (`LOW RISK`, `MEDIUM RISK`, `HIGH RISK`), probability gauge meter, and risk driver breakdown.
- **Reproducible Analysis**: Executable Jupyter notebook and automated `pytest` suite.

---

## 🏗️ Machine Learning Pipeline Architecture

```
Raw Financial Data
       │
       ▼
Data Cleaning & Outlier Removal (data_preprocessing.py)
       │
       ▼
Financial Feature Engineering (feature_engineering.py)
 ├── Income-to-Loan Ratio
 ├── Loan-to-Income Ratio
 ├── Interest Burden & Monthly Payment Ratios
 └── Tenure / History Ratios
       │
       ▼
Stratified Train/Test Split (80% Train / 20% Test)
       │
       ▼
Scikit-Learn ColumnTransformer Pipeline
 ├── Median Imputation + StandardScaler (Numerical)
 └── Mode Imputation + OneHotEncoder (Categorical)
       │
       ▼
Classifier Benchmarking & Class Imbalance Handling
 ├── Logistic Regression
 ├── Decision Tree Classifier
 ├── Random Forest Classifier
 └── XGBoost Classifier (Selected Best Model)
       │
       ▼
Evaluation & Visualization Export (reports/figures/)
 ├── ROC Curves & Precision-Recall
 ├── Confusion Matrix
 └── Feature Importances
       │
       ▼
Model Serialization (models/best_model.pkl)
       │
       ▼
Production Web UI (app.py) & Unit Tests (tests/)
```

---

## 📊 Dataset

The dataset incorporates 5,000 applicant records with 12 core financial attributes:
- **Demographics**: `person_age`, `person_income`, `person_home_ownership`, `person_emp_length`
- **Loan Details**: `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`
- **Credit History**: `cb_person_default_on_file`, `cb_person_cred_hist_length`
- **Target Variable**: `loan_status` (0: Non-Default / Low Risk, 1: Default / High Risk)

---

## 🏆 Model Benchmarking & Results

All models were evaluated on an identical 20% stratified test set (`n=1000`). In credit risk modeling, **ROC-AUC** and **Recall** are prioritized over basic Accuracy to penalize False Negatives (unidentified default risks).

### Performance Metrics Table

| Classifier Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier (Best Model)** 🏆 | **0.834** | **0.633** | **0.791** | **0.704** | **0.8998** |
| **Random Forest Classifier** | 0.828 | 0.628 | 0.759 | 0.687 | 0.8996 |
| **Decision Tree Classifier** | 0.828 | 0.623 | 0.783 | 0.694 | 0.8910 |
| **Logistic Regression** | 0.800 | 0.571 | 0.791 | 0.663 | 0.8770 |

> **Key Takeaway**: XGBoost achieved the highest overall **ROC-AUC (0.8998)** and **F1-Score (0.704)** while capturing **79.1% of default cases (Recall)**.

---

## 💡 Feature Explainability & Key Drivers

1. **Loan-to-Income Ratio (`loan_to_income_ratio`)**: Applicants requesting loans exceeding 35% of annual income demonstrate significantly elevated default probability.
2. **Interest Rate (`loan_int_rate`)**: Higher interest rate tiers increase monthly payment burden, compounding default risk.
3. **Prior Default History (`cb_person_default_on_file`)**: Historical default records serve as strong indicators of future delinquency.
4. **Employment Tenure (`person_emp_length`)**: Longer stable employment correlates with reliable debt repayment behavior.

---

## 📸 Streamlit Web Application Features

The interactive dashboard (`app.py`) consists of 5 dedicated sections:
1. **📊 Dashboard Overview**: High-level metrics cards, target ratio pie chart, raw dataset viewer.
2. **🔮 Credit Risk Predictor**: Form matching dataset features, instant Risk Tier classification badge, Plotly probability gauge, and factor breakdown.
3. **📈 Model Performance**: Interactive comparison table, ROC Curves plot, Confusion Matrix heatmap.
4. **💡 Feature Insights**: Global feature importance chart with financial context explanations.
5. **⚠️ Model Safety**: Prominent educational disclaimer notice.

---

## 🚀 Installation & Usage

### 1. Prerequisites & Environment Setup
Clone the repository and set up a Python 3.11+ virtual environment:

```bash
# Clone the repository
git clone https://github.com/your-username/credit-scoring-model.git
cd credit-scoring-model

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset
Download/generate the dataset:

```bash
python download_data.py
```

### 3. Train & Benchmark Models
Run the training pipeline to evaluate all models, export charts, and save `models/best_model.pkl`:

```bash
python -m src.train
```

### 4. Run Pytest Suite
Execute automated unit tests:

```bash
pytest
```

### 5. Launch Streamlit Dashboard
Start the interactive application:

```bash
streamlit run app.py
```

---

## 📁 Repository Structure

```
credit-scoring-model/
│
├── data/
│   ├── raw/                  # Downloaded raw dataset
│   └── processed/            # Processed data outputs
│
├── notebooks/
│   └── 01_credit_scoring_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py # Cleaning & Scikit-learn ColumnTransformer
│   ├── feature_engineering.py# Custom Financial Feature Extractor
│   ├── train.py              # Model training & pipeline selection
│   ├── evaluate.py           # Evaluation metrics & figure exports
│   └── predict.py            # Inference wrapper & risk drivers
│
├── models/
│   ├── best_model.pkl        # Serialized best model pipeline
│   └── model_metadata.json   # Model performance metrics & features
│
├── reports/
│   └── figures/              # Saved ROC curves & confusion matrices
│
├── tests/
│   └── test_pipeline.py      # Automated unit tests
│
├── app.py                    # Streamlit Dashboard Application
├── download_data.py          # Data acquisition script
├── conftest.py               # Pytest configuration
├── requirements.txt          # Dependencies
├── README.md                 # Documentation
├── .gitignore                # Git ignore configuration
└── LICENSE                   # MIT License
```

---

## ⚠️ Educational Disclaimer & Limitations

- **Educational Purpose**: This application is strictly an educational machine-learning demonstration and should not be used as a real-world lending or automated financial decision system.
- **Fairness & Audit**: Real-world underwriting requires legal compliance (ECOA, FCRA) and fair-lending bias mitigation audits.

---

## 📜 License
Distributed under the [MIT License](LICENSE).
