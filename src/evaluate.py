"""
src/evaluate.py
---------------
Model evaluation module computing Accuracy, Precision, Recall, F1-Score, ROC-AUC,
Confusion Matrices, ROC curves, and exporting visualizations to reports/figures/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

FIGURES_DIR = os.path.join("reports", "figures")


def ensure_figures_dir():
    """Ensure output figures directory exists."""
    os.makedirs(FIGURES_DIR, exist_ok=True)


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Compute standard classification evaluation metrics."""
    y_pred = model.predict(X_test)
    
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = y_pred
        
    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_proba))
    }
    return metrics


def create_comparison_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Format model evaluation results into a comparison table sorted by ROC-AUC."""
    df_results = pd.DataFrame.from_dict(results, orient="index")
    df_results = df_results[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
    df_results = df_results.sort_values(by="ROC-AUC", ascending=False)
    return df_results


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, model_name: str, filename: str = "confusion_matrix.png"):
    """Generate and save confusion matrix heatmap."""
    ensure_figures_dir()
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Non-Default (0)", "Default (1)"],
                yticklabels=["Non-Default (0)", "Default (1)"])
    plt.title(f"Confusion Matrix - {model_name}", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    
    filepath = os.path.join(FIGURES_DIR, filename)
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {filepath}")


def plot_roc_curves(models_dict: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series, filename: str = "roc_curves.png"):
    """Generate and save ROC curve comparisons for all models."""
    ensure_figures_dir()
    plt.figure(figsize=(8, 6))
    
    for name, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc_val = roc_auc_score(y_test, y_proba)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", linewidth=2)
            
    plt.plot([0, 1], [0, 1], "k--", label="Random Chance (AUC = 0.500)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve Model Comparison", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(FIGURES_DIR, filename)
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved ROC curves plot to {filepath}")


def plot_feature_importance(feature_names: List[str], importances: np.ndarray, model_name: str, top_n: int = 15, filename: str = "feature_importance.png"):
    """Generate and save feature importance chart."""
    ensure_figures_dir()
    df_imp = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    df_imp = df_imp.sort_values(by="Importance", ascending=False).head(top_n)
    
    plt.figure(figsize=(9, 6))
    sns.barplot(x="Importance", y="Feature", data=df_imp, hue="Feature", palette="viridis", legend=False)
    plt.title(f"Top {top_n} Feature Importances - {model_name}", fontsize=12, fontweight="bold")
    plt.xlabel("Relative Importance Score")
    plt.ylabel("Feature Name")
    plt.tight_layout()
    
    filepath = os.path.join(FIGURES_DIR, filename)
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved feature importance plot to {filepath}")
