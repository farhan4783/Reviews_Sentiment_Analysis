"""
Comprehensive model evaluation module.
Provides detailed analysis and visualization of model performance.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, confusion_matrix,
                            classification_report)
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import seaborn as sns

from config import MODEL_PATHS, VECTORIZER_PATHS, RESULTS_DIR, DATASET_PATH, TRAINING_CONFIG
from utils import (load_model, save_json, plot_confusion_matrix, plot_roc_curve,
                  plot_model_comparison, save_classification_report, logger)
from preprocessing import preprocess_text

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def load_test_data(test_size: float = 0.2, random_state: int = 42,
                  max_samples: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and prepare test data for evaluation.
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    logger.info("Loading dataset for evaluation...")
    data = pd.read_csv(DATASET_PATH)
    
    if max_samples:
        data = data.head(max_samples)
    
    # Encode labels
    data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})
    
    # Preprocess
    logger.info("Preprocessing reviews...")
    data['review'] = data['review'].apply(preprocess_text)
    
    # Load vectorizer
    vectorizer = load_model(VECTORIZER_PATHS['tfidf'])
    X = vectorizer.transform(data['review']).toarray()
    y = data['sentiment'].values
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

def evaluate_single_model(model_name: str, X_test: np.ndarray, 
                         y_test: np.ndarray) -> Dict:
    """
    Evaluate a single model and return detailed metrics.
    
    Args:
        model_name: Name of the model to evaluate
        X_test: Test features
        y_test: Test labels
    
    Returns:
        Dictionary with evaluation metrics
    """
    model_path = MODEL_PATHS.get(model_name)
    if not model_path or not model_path.exists():
        raise FileNotFoundError(f"Model '{model_name}' not found")
    
    logger.info(f"Evaluating {model_name}...")
    model = load_model(model_path)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Get probabilities if available
    try:
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_proba = model.decision_function(X_test)
        else:
            y_proba = y_pred
        roc_auc = roc_auc_score(y_test, y_proba)
    except:
        roc_auc = 0.0
        y_proba = y_pred
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc,
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['true_negatives'] = int(cm[0, 0])
    metrics['false_positives'] = int(cm[0, 1])
    metrics['false_negatives'] = int(cm[1, 0])
    metrics['true_positives'] = int(cm[1, 1])
    
    return metrics, y_pred, y_proba

def evaluate_all_models(X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Evaluate all available models.
    
    Returns:
        Dictionary with results for each model
    """
    results = {}
    
    for model_name in MODEL_PATHS.keys():
        if model_name == 'best_model':
            continue
        
        model_path = MODEL_PATHS[model_name]
        if not model_path.exists():
            logger.warning(f"Model '{model_name}' not found, skipping...")
            continue
        
        try:
            metrics, _, _ = evaluate_single_model(model_name, X_test, y_test)
            results[model_name] = metrics
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            continue
    
    return results

def plot_learning_curves(model_name: str, X_train: np.ndarray, 
                         y_train: np.ndarray, save_path: Path = None) -> None:
    """
    Plot learning curves for a model.
    
    Args:
        model_name: Name of the model
        X_train: Training features
        y_train: Training labels
        save_path: Path to save the plot
    """
    model_path = MODEL_PATHS.get(model_name)
    if not model_path or not model_path.exists():
        logger.warning(f"Model '{model_name}' not found")
        return
    
    logger.info(f"Generating learning curves for {model_name}...")
    model = load_model(model_path)
    
    # Calculate learning curve
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        cv=5,
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy'
    )
    
    # Calculate mean and std
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, label='Training score', color='blue', marker='o')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color='blue')
    plt.plot(train_sizes, val_mean, label='Cross-validation score', 
             color='orange', marker='s')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.15, color='orange')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('Accuracy Score')
    plt.title(f'Learning Curves - {model_name.replace("_", " ").title()}')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Learning curves saved to {save_path}")
    
    plt.close()

def plot_metrics_comparison(results: Dict, save_path: Path = None) -> None:
    """
    Plot comparison of all metrics across models.
    
    Args:
        results: Dictionary with model results
        save_path: Path to save the plot
    """
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    models = list(results.keys())
    
    # Prepare data
    data = {metric: [] for metric in metrics_to_plot}
    for model in models:
        for metric in metrics_to_plot:
            data[metric].append(results[model].get(metric, 0))
    
    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        bars = ax.bar(models, data[metric], color='steelblue', alpha=0.8)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()} Comparison')
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([min(data[metric]) - 0.05, 1.0])
    
    # Remove extra subplot
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Metrics comparison saved to {save_path}")
    
    plt.close()

def generate_evaluation_report(results: Dict, save_path: Path) -> None:
    """
    Generate comprehensive evaluation report.
    
    Args:
        results: Dictionary with model results
        save_path: Path to save the report
    """
    report = {
        'models': results,
        'summary': {}
    }
    
    # Find best model for each metric
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    for metric in metrics:
        best_model = max(results, key=lambda x: results[x].get(metric, 0))
        best_score = results[best_model].get(metric, 0)
        report['summary'][f'best_{metric}'] = {
            'model': best_model,
            'score': best_score
        }
    
    # Overall best model (based on F1)
    best_overall = max(results, key=lambda x: results[x].get('f1', 0))
    report['summary']['best_overall'] = best_overall
    
    # Save report
    save_json(report, save_path)
    logger.info(f"Evaluation report saved to {save_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("MODEL EVALUATION SUMMARY")
    print("="*70)
    for metric in metrics:
        best = report['summary'][f'best_{metric}']
        print(f"Best {metric.upper():10s}: {best['model']:20s} ({best['score']:.4f})")
    print(f"\nOverall Best Model: {best_overall}")
    print("="*70)

def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate sentiment analysis models')
    parser.add_argument('--test', action='store_true', help='Use small dataset for testing')
    parser.add_argument('--model', type=str, help='Evaluate specific model only')
    
    args = parser.parse_args()
    
    # Load test data
    max_samples = 1000 if args.test else None
    X_train, X_test, y_train, y_test = load_test_data(
        test_size=TRAINING_CONFIG['test_size'],
        random_state=TRAINING_CONFIG['random_state'],
        max_samples=max_samples
    )
    
    logger.info(f"Test set size: {len(y_test)}")
    
    # Evaluate models
    if args.model:
        # Evaluate single model
        metrics, y_pred, y_proba = evaluate_single_model(args.model, X_test, y_test)
        
        print(f"\n{args.model.upper()} Evaluation:")
        print("-" * 50)
        for metric, value in metrics.items():
            if metric != 'confusion_matrix':
                print(f"{metric:20s}: {value:.4f}" if isinstance(value, float) else f"{metric:20s}: {value}")
        
        # Generate visualizations
        plot_confusion_matrix(y_test, y_pred,
                            title=f'Confusion Matrix - {args.model}',
                            save_path=RESULTS_DIR / f'eval_confusion_matrix_{args.model}.png')
        
        if hasattr(y_proba, '__len__'):
            plot_roc_curve(y_test, y_proba,
                          title=f'ROC Curve - {args.model}',
                          save_path=RESULTS_DIR / f'eval_roc_curve_{args.model}.png')
        
        plot_learning_curves(args.model, X_train, y_train,
                           save_path=RESULTS_DIR / f'eval_learning_curves_{args.model}.png')
    else:
        # Evaluate all models
        results = evaluate_all_models(X_test, y_test)
        
        # Generate comprehensive report
        generate_evaluation_report(results, RESULTS_DIR / 'evaluation_report.json')
        
        # Generate visualizations
        plot_metrics_comparison(results, 
                              save_path=RESULTS_DIR / 'eval_metrics_comparison.png')
        
        # Generate individual model reports
        for model_name in results.keys():
            try:
                _, y_pred, y_proba = evaluate_single_model(model_name, X_test, y_test)
                
                plot_confusion_matrix(y_test, y_pred,
                                    title=f'Confusion Matrix - {model_name}',
                                    save_path=RESULTS_DIR / f'eval_confusion_matrix_{model_name}.png')
                
                save_classification_report(y_test, y_pred,
                                         RESULTS_DIR / f'eval_classification_report_{model_name}.json')
            except Exception as e:
                logger.error(f"Error generating reports for {model_name}: {e}")
    
    logger.info(f"Evaluation complete! Results saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
