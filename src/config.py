"""
Configuration module for sentiment analysis project.
Centralizes all settings, paths, and hyperparameters.
"""
import os
from pathlib import Path
from typing import Dict, Any, List

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Data paths
DATASET_PATH = PROJECT_ROOT / "IMDB-Dataset.csv"

# Model paths
MODEL_PATHS = {
    'logistic_regression': MODELS_DIR / 'logistic_regression.pkl',
    'svm': MODELS_DIR / 'svm.pkl',
    'random_forest': MODELS_DIR / 'random_forest.pkl',
    'xgboost': MODELS_DIR / 'xgboost.pkl',
    'naive_bayes': MODELS_DIR / 'naive_bayes.pkl',
    'best_model': MODELS_DIR / 'best_model.pkl',
}

# Vectorizer paths
VECTORIZER_PATHS = {
    'bow': MODELS_DIR / 'bow_vectorizer.pkl',
    'tfidf': MODELS_DIR / 'tfidf_vectorizer.pkl',
}

# Preprocessing configuration
PREPROCESSING_CONFIG = {
    'remove_html': True,
    'remove_urls': True,
    'remove_emails': True,
    'remove_special_chars': True,
    'convert_lowercase': True,
    'remove_stopwords': True,
    'use_lemmatization': True,  # If False, uses stemming
    'expand_contractions': True,
    'remove_numbers': False,
    'min_word_length': 2,
}

# Common English contractions
CONTRACTIONS = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "cannot",
    "can't've": "cannot have",
    "could've": "could have",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "how'd": "how did",
    "how'll": "how will",
    "how's": "how is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'll": "what will",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "where's": "where is",
    "who'd": "who would",
    "who'll": "who will",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}

# Feature extraction configuration
FEATURE_CONFIG = {
    'bow': {
        'max_features': 5000,
        'ngram_range': (1, 2),  # unigrams and bigrams
        'min_df': 2,
        'max_df': 0.95,
    },
    'tfidf': {
        'max_features': 5000,
        'ngram_range': (1, 2),
        'min_df': 2,
        'max_df': 0.95,
        'use_idf': True,
        'sublinear_tf': True,
    }
}

# Model hyperparameters
MODEL_PARAMS = {
    'logistic_regression': {
        'C': 1.0,
        'max_iter': 1000,
        'solver': 'liblinear',
        'random_state': 42,
    },
    'svm': {
        'C': 1.0,
        'max_iter': 1000,
        'random_state': 42,
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 20,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42,
        'n_jobs': -1,
    },
    'xgboost': {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'random_state': 42,
        'n_jobs': -1,
    },
    'naive_bayes': {
        'alpha': 1.0,
    }
}

# Training configuration
TRAINING_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
    'use_stratified_split': True,
}

# Evaluation configuration
EVALUATION_CONFIG = {
    'metrics': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
    'generate_confusion_matrix': True,
    'generate_roc_curve': True,
    'generate_learning_curves': True,
    'save_classification_report': True,
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': RESULTS_DIR / 'training.log',
}

def get_config() -> Dict[str, Any]:
    """Get complete configuration dictionary."""
    return {
        'paths': {
            'project_root': PROJECT_ROOT,
            'data_dir': DATA_DIR,
            'models_dir': MODELS_DIR,
            'results_dir': RESULTS_DIR,
            'dataset': DATASET_PATH,
            'models': MODEL_PATHS,
            'vectorizers': VECTORIZER_PATHS,
        },
        'preprocessing': PREPROCESSING_CONFIG,
        'features': FEATURE_CONFIG,
        'models': MODEL_PARAMS,
        'training': TRAINING_CONFIG,
        'evaluation': EVALUATION_CONFIG,
        'logging': LOGGING_CONFIG,
    }
