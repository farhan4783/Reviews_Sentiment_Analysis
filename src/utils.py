"""
Utility functions for sentiment analysis project.
Includes logging, model management, and visualization helpers.
"""
import logging
import pickle
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from config import LOGGING_CONFIG, RESULTS_DIR

# Set up logging
def setup_logging(log_file: Path = None, level: str = 'INFO') -> logging.Logger:
    """Configure and return logger."""
    if log_file is None:
        log_file = LOGGING_CONFIG['log_file']
    
    logging.basicConfig(
        level=getattr(logging, level),
        format=LOGGING_CONFIG['format'],
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# Model management
def save_model(model: Any, filepath: Path) -> None:
    """Save a model to disk using pickle."""
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving model to {filepath}: {e}")
        raise

def load_model(filepath: Path) -> Any:
    """Load a model from disk."""
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")
        return model
    except FileNotFoundError:
        logger.error(f"Model file not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error loading model from {filepath}: {e}")
        raise

def save_json(data: Dict, filepath: Path) -> None:
    """Save dictionary to JSON file."""
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Data saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving JSON to {filepath}: {e}")
        raise

def load_json(filepath: Path) -> Dict:
    """Load dictionary from JSON file."""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        logger.info(f"Data loaded from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Error loading JSON from {filepath}: {e}")
        raise

# Visualization functions
def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         title: str = 'Confusion Matrix',
                         save_path: Path = None) -> None:
    """Plot and optionally save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    plt.close()

def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray,
                   title: str = 'ROC Curve',
                   save_path: Path = None) -> float:
    """Plot ROC curve and return AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path}")
    
    plt.close()
    return roc_auc

def plot_model_comparison(results: Dict[str, Dict[str, float]],
                         metric: str = 'accuracy',
                         save_path: Path = None) -> None:
    """Plot comparison of multiple models."""
    models = list(results.keys())
    scores = [results[model][metric] for model in models]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores, color='steelblue', alpha=0.8)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    plt.xlabel('Model')
    plt.ylabel(metric.capitalize())
    plt.title(f'Model Comparison - {metric.capitalize()}')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([min(scores) - 0.05, max(scores) + 0.05])
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Model comparison saved to {save_path}")
    
    plt.close()

def plot_feature_importance(feature_names: List[str], importances: np.ndarray,
                           top_n: int = 20, title: str = 'Feature Importance',
                           save_path: Path = None) -> None:
    """Plot top N most important features."""
    # Get top N features
    indices = np.argsort(importances)[-top_n:]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), top_importances, color='steelblue', alpha=0.8)
    plt.yticks(range(top_n), top_features)
    plt.xlabel('Importance')
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")
    
    plt.close()

def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                               save_path: Path) -> Dict:
    """Generate and save classification report."""
    report_dict = classification_report(
        y_true, y_pred,
        target_names=['Negative', 'Positive'],
        output_dict=True
    )
    
    # Save as JSON
    save_json(report_dict, save_path)
    
    # Also save as text
    text_path = save_path.with_suffix('.txt')
    report_text = classification_report(
        y_true, y_pred,
        target_names=['Negative', 'Positive']
    )
    with open(text_path, 'w') as f:
        f.write(report_text)
    
    logger.info(f"Classification report saved to {save_path}")
    return report_dict

def print_metrics(metrics: Dict[str, float], model_name: str = '') -> None:
    """Pretty print evaluation metrics."""
    if model_name:
        print(f"\n{'='*50}")
        print(f"  {model_name}")
        print(f"{'='*50}")
    
    for metric, value in metrics.items():
        print(f"{metric.capitalize():15s}: {value:.4f}")
    print()
