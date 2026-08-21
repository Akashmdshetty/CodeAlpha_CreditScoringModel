"""
src/train.py
------------
Model training pipeline. Fits Logistic Regression, Decision Tree, Random Forest,
and XGBoost classifiers, performs class imbalance handling, evaluates test set
performance, selects the best model, and saves the binary pipeline to models/best_model.pkl.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.data_preprocessing import load_raw_data, clean_data, get_column_types, build_preprocessing_pipeline, get_train_test_splits
from src.feature_engineering import FinancialFeatureExtractor
from src.evaluate import evaluate_model, create_comparison_table, plot_confusion_matrix, plot_roc_curves, plot_feature_importance

MODELS_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")


def get_transformed_feature_names(pipeline: Pipeline, raw_num_cols: list, raw_cat_cols: list) -> list:
    """Helper to extract feature names from fitted ColumnTransformer inside Pipeline."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        encoded_cat_cols = list(cat_encoder.get_feature_names_out(raw_cat_cols))
        return raw_num_cols + encoded_cat_cols
    except Exception as e:
        print(f"Could not automatically extract feature names out: {e}")
        return [f"feature_{i}" for i in range(50)]


def train_and_evaluate_all():
    """Main training workflow."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("=" * 60)
    print("1. LOADING AND CLEANING DATA")
    print("=" * 60)
    df_raw = load_raw_data()
    df_clean = clean_data(df_raw)
    print(f"Cleaned dataset shape: {df_clean.shape}")
    
    print("\n" + "=" * 60)
    print("2. STRATIFIED TRAIN / TEST SPLIT")
    print("=" * 60)
    X_train, X_test, y_train, y_test = get_train_test_splits(df_clean, target_col="loan_status", test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Calculate class imbalance ratio for XGBoost scale_pos_weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / max(pos_count, 1)
    print(f"Target class distribution - Non-Default (0): {neg_count}, Default (1): {pos_count}")
    print(f"Class Imbalance Weight (scale_pos_weight): {scale_pos_weight:.2f}")
    
    # Preview engineered columns to get numerical and categorical feature names
    fe = FinancialFeatureExtractor()
    X_train_fe = fe.transform(X_train)
    num_cols, cat_cols = get_column_types(X_train_fe, target_col="loan_status")
    
    print(f"Numerical features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")
    
    # Preprocessor definition
    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    
    # Candidate Classifiers
    candidate_models = {
        "Logistic Regression": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.08, scale_pos_weight=scale_pos_weight, random_state=42, eval_metric="logloss"
        )
    }
    
    fitted_pipelines = {}
    evaluation_results = {}
    
    print("\n" + "=" * 60)
    print("3. TRAINING & EVALUATING MODELS")
    print("=" * 60)
    
    for name, clf in candidate_models.items():
        print(f"Training {name}...")
        pipeline = Pipeline([
            ("feature_engineer", FinancialFeatureExtractor()),
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])
        
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        
        metrics = evaluate_model(pipeline, X_test, y_test)
        evaluation_results[name] = metrics
        print(f" -> {name} Metrics: {metrics}")
        
    # Generate Comparison Table
    print("\n" + "=" * 60)
    print("4. MODEL COMPARISON RESULTS")
    print("=" * 60)
    df_comparison = create_comparison_table(evaluation_results)
    print(df_comparison.to_string())
    
    # Select Best Model based on ROC-AUC
    best_model_name = df_comparison.index[0]
    best_pipeline = fitted_pipelines[best_model_name]
    best_metrics = evaluation_results[best_model_name]
    
    print("\n" + "=" * 60)
    print(f"5. BEST MODEL SELECTED: {best_model_name} (ROC-AUC: {best_metrics['ROC-AUC']:.4f})")
    print("=" * 60)
    
    # Save visualizations
    plot_roc_curves(fitted_pipelines, X_test, y_test, filename="roc_curves.png")
    
    best_y_pred = best_pipeline.predict(X_test)
    plot_confusion_matrix(y_test, best_y_pred, model_name=best_model_name, filename="confusion_matrix_best.png")
    
    # Extract Feature Importance if available
    clf = best_pipeline.named_steps["classifier"]
    feature_names = get_transformed_feature_names(best_pipeline, num_cols, cat_cols)
    
    if hasattr(clf, "feature_importances_"):
        plot_feature_importance(feature_names, clf.feature_importances_, model_name=best_model_name, filename="feature_importance.png")
    elif hasattr(clf, "coef_"):
        plot_feature_importance(feature_names, np.abs(clf.coef_[0]), model_name=best_model_name, filename="feature_importance.png")
        
    # Save Best Model Pipeline
    print(f"\nSaving best pipeline to {BEST_MODEL_PATH}...")
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    
    # Save Model Metadata
    metadata = {
        "best_model_name": best_model_name,
        "metrics": best_metrics,
        "all_model_results": evaluation_results,
        "num_features": num_cols,
        "cat_features": cat_cols,
        "transformed_feature_names": feature_names,
        "dataset_shape": list(df_clean.shape),
        "trained_timestamp": datetime.now().isoformat()
    }
    
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Saved metadata to {METADATA_PATH}.")
    print("\nTraining and evaluation pipeline completed successfully!")
    return best_pipeline, metadata


if __name__ == "__main__":
    train_and_evaluate_all()
