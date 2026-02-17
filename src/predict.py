"""
Enhanced prediction script with confidence scores and multiple model support.
"""
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from preprocessing import preprocess_text
from config import MODEL_PATHS, VECTORIZER_PATHS, RESULTS_DIR
from utils import load_model, load_json, logger

class SentimentPredictor:
    """Class for making sentiment predictions with trained models."""
    
    def __init__(self, model_name: str = 'best_model', vectorizer_type: str = 'tfidf'):
        """
        Initialize predictor with specified model and vectorizer.
        
        Args:
            model_name: Name of the model to use ('best_model', 'logistic_regression', etc.)
            vectorizer_type: Type of vectorizer ('tfidf' or 'bow')
        """
        self.model_name = model_name
        self.vectorizer_type = vectorizer_type
        self.model = None
        self.vectorizer = None
        self.load_model_and_vectorizer()
    
    def load_model_and_vectorizer(self) -> None:
        """Load the model and vectorizer from disk."""
        try:
            # Load model
            model_path = MODEL_PATHS.get(self.model_name)
            if not model_path or not model_path.exists():
                raise FileNotFoundError(
                    f"Model '{self.model_name}' not found. Please train the model first."
                )
            self.model = load_model(model_path)
            
            # Load vectorizer
            vectorizer_path = VECTORIZER_PATHS.get(self.vectorizer_type)
            if not vectorizer_path or not vectorizer_path.exists():
                raise FileNotFoundError(
                    f"Vectorizer '{self.vectorizer_type}' not found. Please train the model first."
                )
            self.vectorizer = load_model(vectorizer_path)
            
            logger.info(f"Loaded model: {self.model_name}, vectorizer: {self.vectorizer_type}")
        except Exception as e:
            logger.error(f"Error loading model or vectorizer: {e}")
            raise
    
    def preprocess_and_vectorize(self, text: str) -> np.ndarray:
        """Preprocess text and convert to feature vector."""
        # Preprocess
        processed_text = preprocess_text(text)
        
        # Vectorize
        X = self.vectorizer.transform([processed_text]).toarray()
        return X
    
    def predict(self, text: str) -> Tuple[str, float]:
        """
        Predict sentiment for a single text.
        
        Args:
            text: Input text to analyze
        
        Returns:
            sentiment: 'Positive' or 'Negative'
            confidence: Confidence score (0-1)
        """
        # Get feature vector
        X = self.preprocess_and_vectorize(text)
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        sentiment = "Positive" if prediction == 1 else "Negative"
        
        # Get confidence score
        confidence = self.get_confidence(X)
        
        return sentiment, confidence
    
    def get_confidence(self, X: np.ndarray) -> float:
        """Get confidence score for prediction."""
        try:
            if hasattr(self.model, 'predict_proba'):
                # For models with probability estimates
                proba = self.model.predict_proba(X)[0]
                confidence = max(proba)
            elif hasattr(self.model, 'decision_function'):
                # For SVM and similar models
                decision = self.model.decision_function(X)[0]
                # Convert to probability-like score
                confidence = 1 / (1 + np.exp(-abs(decision)))
            else:
                # Fallback: no confidence available
                confidence = 1.0
            return float(confidence)
        except Exception as e:
            logger.warning(f"Could not get confidence score: {e}")
            return 1.0
    
    def predict_batch(self, texts: list) -> list:
        """
        Predict sentiment for multiple texts.
        
        Args:
            texts: List of input texts
        
        Returns:
            List of tuples (sentiment, confidence)
        """
        results = []
        for text in texts:
            sentiment, confidence = self.predict(text)
            results.append((sentiment, confidence))
        return results
    
    def get_detailed_prediction(self, text: str) -> Dict:
        """
        Get detailed prediction with probabilities and metadata.
        
        Returns:
            Dictionary with prediction details
        """
        X = self.preprocess_and_vectorize(text)
        prediction = self.model.predict(X)[0]
        
        result = {
            'text': text,
            'sentiment': "Positive" if prediction == 1 else "Negative",
            'label': int(prediction),
            'model': self.model_name,
            'vectorizer': self.vectorizer_type,
        }
        
        # Add probabilities if available
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0]
            result['probability_negative'] = float(proba[0])
            result['probability_positive'] = float(proba[1])
            result['confidence'] = float(max(proba))
        elif hasattr(self.model, 'decision_function'):
            decision = self.model.decision_function(X)[0]
            result['decision_score'] = float(decision)
            result['confidence'] = float(1 / (1 + np.exp(-abs(decision))))
        else:
            result['confidence'] = 1.0
        
        return result

def compare_models(text: str, vectorizer_type: str = 'tfidf') -> Dict:
    """
    Compare predictions from all available models.
    
    Args:
        text: Input text to analyze
        vectorizer_type: Type of vectorizer to use
    
    Returns:
        Dictionary with predictions from all models
    """
    results = {}
    
    for model_name in MODEL_PATHS.keys():
        if model_name == 'best_model':
            continue
        
        model_path = MODEL_PATHS[model_name]
        if not model_path.exists():
            continue
        
        try:
            predictor = SentimentPredictor(model_name, vectorizer_type)
            sentiment, confidence = predictor.predict(text)
            results[model_name] = {
                'sentiment': sentiment,
                'confidence': confidence
            }
        except Exception as e:
            logger.warning(f"Could not get prediction from {model_name}: {e}")
            continue
    
    return results

def predict_sentiment(review: str, model_name: str = 'best_model', 
                     vectorizer_type: str = 'tfidf') -> str:
    """
    Simple prediction function for backward compatibility.
    
    Args:
        review: Text to analyze
        model_name: Model to use
        vectorizer_type: Vectorizer type
    
    Returns:
        Sentiment string
    """
    predictor = SentimentPredictor(model_name, vectorizer_type)
    sentiment, confidence = predictor.predict(review)
    return sentiment

def main():
    """Example usage of the prediction system."""
    # Sample reviews
    positive_review = """
    This movie was absolutely fantastic! The acting was superb, the plot was engaging,
    and the cinematography was breathtaking. I would highly recommend it to anyone
    who loves great cinema. A true masterpiece!
    """
    
    negative_review = """
    Terrible. Complete trash. Brainless tripe. Insulting to anyone who isn't an 8 year
    old fan boy. I'm actually pretty disgusted that this movie is making the money it is.
    The plot was nonsensical and the acting was wooden. A complete waste of time.
    """
    
    print("="*70)
    print("SENTIMENT ANALYSIS - ENHANCED PREDICTION SYSTEM")
    print("="*70)
    
    # Load best model
    try:
        predictor = SentimentPredictor()
        
        # Predict positive review
        print("\n" + "-"*70)
        print("REVIEW 1 (Expected: Positive)")
        print("-"*70)
        print(positive_review.strip())
        print("\n" + "-"*70)
        result = predictor.get_detailed_prediction(positive_review)
        print(f"Prediction: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        if 'probability_positive' in result:
            print(f"Probability Positive: {result['probability_positive']:.2%}")
            print(f"Probability Negative: {result['probability_negative']:.2%}")
        
        # Predict negative review
        print("\n" + "-"*70)
        print("REVIEW 2 (Expected: Negative)")
        print("-"*70)
        print(negative_review.strip())
        print("\n" + "-"*70)
        result = predictor.get_detailed_prediction(negative_review)
        print(f"Prediction: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        if 'probability_positive' in result:
            print(f"Probability Positive: {result['probability_positive']:.2%}")
            print(f"Probability Negative: {result['probability_negative']:.2%}")
        
        # Compare models
        print("\n" + "="*70)
        print("MODEL COMPARISON")
        print("="*70)
        comparison = compare_models(negative_review)
        for model_name, pred in comparison.items():
            print(f"{model_name:20s}: {pred['sentiment']:8s} (confidence: {pred['confidence']:.2%})")
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please run train.py first to train the models.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        logger.error(f"Error in prediction: {e}", exc_info=True)

if __name__ == "__main__":
    main()
