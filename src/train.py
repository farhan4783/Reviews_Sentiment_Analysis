"""
Enhanced training script with multiple ML models and comprehensive evaluation.
Supports Logistic Regression, SVM, Random Forest, XGBoost, and Naive Bayes.
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from typing import Dict, Tuple, Any
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")

from preprocessing import preprocess_text
from config import (DATASET_PATH, MODEL_PATHS, VECTORIZER_PATHS, 
                   FEATURE_CONFIG, MODEL_PARAMS, TRAINING_CONFIG, RESULTS_DIR)
from utils import (save_model, save_json, plot_confusion_matrix, plot_roc_curve,
                  plot_model_comparison, save_classification_report, 
                  print_metrics, logger)

def load_and_prepare_data(test_mode: bool = False) -> pd.DataFrame:
    """Load and prepare the dataset."""
    logger.info("Loading dataset...")
    data = pd.read_csv(DATASET_PATH)
    
    # Use subset for testing
    if test_mode:
        logger.info("Running in TEST mode (1000 rows)...")
        data = data.head(1000)
    
    # Label encoding
    logger.info("Encoding labels...")
    data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})
    
    return data

def preprocess_reviews(data: pd.DataFrame) -> pd.DataFrame:
    """Preprocess all reviews in the dataset."""
    logger.info(f"Preprocessing {len(data)} reviews...")
    data['review'] = data['review'].apply(preprocess_text)
    logger.info("Preprocessing complete.")
    return data

def create_features(data: pd.DataFrame, 
                   vectorizer_type: str = 'tfidf') -> Tuple[np.ndarray, np.ndarray, Any]:
    """
    Create feature vectors using specified vectorizer.
    
    Args:
        data: DataFrame with preprocessed reviews
        vectorizer_type: 'bow' or 'tfidf'
    
    Returns:
        X: Feature matrix
        y: Labels
        vectorizer: Fitted vectorizer object
    """
    logger.info(f"Creating features using {vectorizer_type.upper()}...")
    
    if vectorizer_type == 'bow':
        config = FEATURE_CONFIG['bow']
        vectorizer = CountVectorizer(
            max_features=config['max_features'],
            ngram_range=config['ngram_range'],
            min_df=config['min_df'],
            max_df=config['max_df']
        )
    else:  # tfidf
        config = FEATURE_CONFIG['tfidf']
        vectorizer = TfidfVectorizer(
            max_features=config['max_features'],
            ngram_range=config['ngram_range'],
            min_df=config['min_df'],
            max_df=config['max_df'],
            use_idf=config['use_idf'],
            sublinear_tf=config['sublinear_tf']
        )
    
    X = vectorizer.fit_transform(data['review']).toarray()
    y = data['sentiment'].values
    
    logger.info(f"Feature matrix shape: {X.shape}")
    return X, y, vectorizer

def train_and_evaluate_model(model: Any, model_name: str,
                             X_train: np.ndarray, X_test: np.ndarray,
                             y_train: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    Train a model and evaluate its performance.
    
    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"Training {model_name}...")
    model.fit(X_train, y_train)
    
    logger.info(f"Evaluating {model_name}...")
    y_pred = model.predict(X_test)
    
    # Get probability predictions for ROC-AUC (if available)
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
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc
    }
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, 
                                cv=TRAINING_CONFIG['cv_folds'], 
                                scoring='accuracy')
    metrics['cv_accuracy_mean'] = cv_scores.mean()
    metrics['cv_accuracy_std'] = cv_scores.std()
    
    return metrics

def initialize_models() -> Dict[str, Any]:
    """Initialize all models with configured hyperparameters."""
    models = {
        'logistic_regression': LogisticRegression(**MODEL_PARAMS['logistic_regression']),
        'svm': LinearSVC(**MODEL_PARAMS['svm']),
        'random_forest': RandomForestClassifier(**MODEL_PARAMS['random_forest']),
        'naive_bayes': MultinomialNB(**MODEL_PARAMS['naive_bayes']),
    }
    
    if XGBOOST_AVAILABLE:
        models['xgboost'] = XGBClassifier(**MODEL_PARAMS['xgboost'])
    
    return models

def train_all_models(X_train: np.ndarray, X_test: np.ndarray,
                    y_train: np.ndarray, y_test: np.ndarray) -> Tuple[Dict, Dict]:
    """
    Train all models and collect results.
    
    Returns:
        trained_models: Dictionary of trained model objects
        results: Dictionary of evaluation metrics for each model
    """
    models = initialize_models()
    trained_models = {}
    results = {}
    
    for model_name, model in models.items():
        try:
            metrics = train_and_evaluate_model(
                model, model_name, X_train, X_test, y_train, y_test
            )
            trained_models[model_name] = model
            results[model_name] = metrics
            print_metrics(metrics, model_name.replace('_', ' ').title())
        except Exception as e:
            logger.error(f"Error training {model_name}: {e}")
            continue
    
    return trained_models, results

def save_results(trained_models: Dict, results: Dict, vectorizer: Any,
                vectorizer_type: str, y_test: np.ndarray, 
                X_test: np.ndarray) -> None:
    """Save all models, results, and visualizations."""
    logger.info("Saving models and results...")
    
    # Find best model
    best_model_name = max(results, key=lambda x: results[x]['f1'])
    best_model = trained_models[best_model_name]
    
    logger.info(f"Best model: {best_model_name} (F1: {results[best_model_name]['f1']:.4f})")
    
    # Save all models
    for model_name, model in trained_models.items():
        save_model(model, MODEL_PATHS[model_name])
    
    # Save best model separately
    save_model(best_model, MODEL_PATHS['best_model'])
    
    # Save vectorizer
    vectorizer_path = VECTORIZER_PATHS[vectorizer_type]
    save_model(vectorizer, vectorizer_path)
    
    # Save results as JSON
    results_with_best = {
        'models': results,
        'best_model': best_model_name,
        'vectorizer_type': vectorizer_type
    }
    save_json(results_with_best, RESULTS_DIR / 'training_results.json')
    
    # Generate visualizations
    logger.info("Generating visualizations...")
    
    # Model comparison
    plot_model_comparison(results, metric='accuracy', 
                         save_path=RESULTS_DIR / 'model_comparison_accuracy.png')
    plot_model_comparison(results, metric='f1',
                         save_path=RESULTS_DIR / 'model_comparison_f1.png')
    
    # Best model detailed analysis
    y_pred = best_model.predict(X_test)
    
    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred, 
                         title=f'Confusion Matrix - {best_model_name}',
                         save_path=RESULTS_DIR / f'confusion_matrix_{best_model_name}.png')
    
    # ROC curve
    if hasattr(best_model, 'predict_proba'):
        y_proba = best_model.predict_proba(X_test)[:, 1]
    elif hasattr(best_model, 'decision_function'):
        y_proba = best_model.decision_function(X_test)
    else:
        y_proba = y_pred
    
    plot_roc_curve(y_test, y_proba,
                  title=f'ROC Curve - {best_model_name}',
                  save_path=RESULTS_DIR / f'roc_curve_{best_model_name}.png')
    
    # Classification report
    save_classification_report(y_test, y_pred,
                              RESULTS_DIR / f'classification_report_{best_model_name}.json')
    
    logger.info(f"All results saved to {RESULTS_DIR}")

def main():
    """Main training pipeline."""
    # Check for test mode
    test_mode = '--test' in sys.argv
    vectorizer_type = 'tfidf'  # Can be changed to 'bow'
    
    # Load and prepare data
    data = load_and_prepare_data(test_mode)
    
    # Preprocess reviews
    data = preprocess_reviews(data)
    
    # Create features
    X, y, vectorizer = create_features(data, vectorizer_type)
    
    # Train-test split
    logger.info("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TRAINING_CONFIG['test_size'],
        random_state=TRAINING_CONFIG['random_state'],
        stratify=y if TRAINING_CONFIG['use_stratified_split'] else None
    )
    
    logger.info(f"Training set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    
    # Train all models
    trained_models, results = train_all_models(X_train, X_test, y_train, y_test)
    
    # Save everything
    save_results(trained_models, results, vectorizer, vectorizer_type, 
                y_test, X_test)
    
    logger.info("Training complete!")

if __name__ == "__main__":
    main()
