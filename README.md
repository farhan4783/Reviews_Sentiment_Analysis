# Sentiment Analysis - Enhanced ML System

A comprehensive sentiment analysis system for movie reviews using advanced machine learning models with detailed evaluation and prediction capabilities.

## Features

### 🎯 Advanced ML Models
- **Logistic Regression** - Fast and interpretable baseline
- **Support Vector Machine (SVM)** - Powerful linear classifier
- **Random Forest** - Ensemble method with feature importance
- **XGBoost** - Gradient boosting for superior performance
- **Naive Bayes** - Probabilistic baseline model

### 🔧 Enhanced Preprocessing
- HTML tag removal
- URL and email removal
- Contraction expansion (don't → do not)
- Lemmatization or stemming
- Stopword removal
- Configurable preprocessing pipeline

### 📊 Feature Extraction
- **Bag of Words (BoW)** - Traditional word frequency
- **TF-IDF** - Term frequency-inverse document frequency
- N-gram support (unigrams, bigrams, trigrams)
- Configurable vocabulary size and filtering

### 📈 Comprehensive Evaluation
- Multiple metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC
- Confusion matrices
- ROC curves
- Learning curves
- Cross-validation
- Detailed classification reports

### 🚀 Prediction Capabilities
- Single text prediction with confidence scores
- Batch prediction from CSV/JSON/text files
- Model comparison
- Detailed prediction reports

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Sentiment_Analysis

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Requirements

Create a `requirements.txt` file with:
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
nltk>=3.6.0
matplotlib>=3.4.0
seaborn>=0.11.0
xgboost>=1.5.0
```

## Usage

### 1. Training Models

Train all models on the IMDB dataset:

```bash
cd src
python train.py
```

For quick testing with a smaller dataset:
```bash
python train.py --test
```

This will:
- Preprocess all reviews
- Train 5 different ML models
- Evaluate each model with cross-validation
- Save all models and vectorizers
- Generate performance visualizations
- Create a comprehensive results report

### 2. Making Predictions

#### Single Prediction

```bash
python predict.py
```

This runs the example predictions in the script. To use programmatically:

```python
from predict import SentimentPredictor

# Initialize predictor
predictor = SentimentPredictor(model_name='best_model', vectorizer_type='tfidf')

# Make prediction
sentiment, confidence = predictor.predict("This movie was amazing!")
print(f"Sentiment: {sentiment} (Confidence: {confidence:.2%})")

# Get detailed prediction
result = predictor.get_detailed_prediction("This movie was terrible!")
print(result)
```

#### Batch Prediction

Process multiple reviews from a file:

```bash
# CSV file
python batch_predict.py reviews.csv --output results.csv

# JSON file
python batch_predict.py reviews.json --format json --text-column text

# Text file (one review per line)
python batch_predict.py reviews.txt --format txt

# Specify model and vectorizer
python batch_predict.py reviews.csv --model logistic_regression --vectorizer tfidf
```

### 3. Model Evaluation

Evaluate all models:

```bash
python evaluate.py
```

Evaluate a specific model:

```bash
python evaluate.py --model logistic_regression
```

Quick test with smaller dataset:

```bash
python evaluate.py --test
```

This generates:
- Confusion matrices for each model
- ROC curves
- Learning curves
- Metrics comparison charts
- Comprehensive evaluation report

## Project Structure

```
Sentiment_Analysis/
├── src/
│   ├── config.py           # Configuration and hyperparameters
│   ├── preprocessing.py    # Text preprocessing pipeline
│   ├── utils.py           # Utility functions and visualizations
│   ├── train.py           # Model training script
│   ├── predict.py         # Prediction interface
│   ├── batch_predict.py   # Batch processing script
│   └── evaluate.py        # Model evaluation script
├── models/                # Saved models and vectorizers
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── svm.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── naive_bayes.pkl
│   ├── tfidf_vectorizer.pkl
│   └── bow_vectorizer.pkl
├── results/               # Evaluation results and visualizations
│   ├── training_results.json
│   ├── evaluation_report.json
│   ├── model_comparison_*.png
│   ├── confusion_matrix_*.png
│   ├── roc_curve_*.png
│   └── learning_curves_*.png
├── IMDB-Dataset.csv      # Dataset
└── README.md
```

## Configuration

All settings can be customized in `src/config.py`:

- **Preprocessing**: Toggle features like lemmatization, stopword removal, etc.
- **Feature Extraction**: Adjust vocabulary size, n-gram range, etc.
- **Model Hyperparameters**: Tune parameters for each model
- **Training**: Set test size, cross-validation folds, etc.

## Model Performance

After training, check `results/training_results.json` for detailed metrics:

```json
{
  "models": {
    "logistic_regression": {
      "accuracy": 0.8950,
      "precision": 0.8923,
      "recall": 0.8978,
      "f1": 0.8950,
      "roc_auc": 0.9612
    },
    ...
  },
  "best_model": "logistic_regression"
}
```

## API Reference

### SentimentPredictor Class

```python
from predict import SentimentPredictor

predictor = SentimentPredictor(
    model_name='best_model',      # Model to use
    vectorizer_type='tfidf'        # 'tfidf' or 'bow'
)

# Simple prediction
sentiment, confidence = predictor.predict(text)

# Detailed prediction
result = predictor.get_detailed_prediction(text)

# Batch prediction
results = predictor.predict_batch([text1, text2, text3])
```

### Model Comparison

```python
from predict import compare_models

# Compare all models on a single text
results = compare_models("This movie was great!")
for model, pred in results.items():
    print(f"{model}: {pred['sentiment']} ({pred['confidence']:.2%})")
```

## Examples

### Example 1: Custom Preprocessing

```python
from preprocessing import preprocess_text

custom_config = {
    'remove_html': True,
    'remove_stopwords': False,  # Keep stopwords
    'use_lemmatization': False,  # Use stemming instead
}

processed = preprocess_text("Don't you think this is amazing?", custom_config)
```

### Example 2: Training with Custom Parameters

Modify `src/config.py`:

```python
MODEL_PARAMS = {
    'logistic_regression': {
        'C': 10.0,  # Increase regularization
        'max_iter': 2000,
    },
    ...
}
```

Then run `python train.py`.

## Troubleshooting

### NLTK Data Not Found

If you get NLTK download errors:

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### XGBoost Not Installed

XGBoost is optional. Install with:

```bash
pip install xgboost
```

### Memory Issues

For large datasets, use the test mode:

```bash
python train.py --test
python evaluate.py --test
```

## License

MIT License

## Acknowledgments

- IMDB Dataset for movie reviews
- scikit-learn for ML algorithms
- NLTK for text preprocessing
