import pickle
import numpy as np
from preprocessing import preprocess_pipeline
from sklearn.feature_extraction.text import CountVectorizer

def predict_sentiment(review):
    # Load model and vocabulary
    print("Loading model and vocabulary...")
    try:
        model = pickle.load(open('../models/model1.pkl', 'rb'))
        vocabulary = pickle.load(open('../models/bow.pkl', 'rb'))
    except FileNotFoundError:
        print("Error: Model files not found. Please run train.py first.")
        return

    # Create CountVectorizer with loaded vocabulary
    cv = CountVectorizer(vocabulary=vocabulary)
    
    # Preprocess the review
    print("Preprocessing review...")
    processed_review = preprocess_pipeline(review)
    
    # Vectorize
    # Input to transform must be an iterable (list of strings)
    X = cv.transform([processed_review]).toarray()
    
    # Predict
    prediction = model.predict(X)
    
    sentiment = "Positive" if prediction[0] == 1 else "Negative"
    return sentiment

if __name__ == "__main__":
    # Example usage
    sample_review = """Terrible. Complete trash. Brainless tripe. Insulting to anyone who isn't an 8 year old fan boy. Im actually pretty disgusted that this movie is making the money it is - what does it say about the people who brainlessly hand over the hard earned cash to be 'entertained' in this fashion and then come here to leave a positive 8.8 review?? Oh yes, they are morons. Its the only sensible conclusion to draw. How anyone can rate this movie amongst the pantheon of great titles is beyond me."""
    
    print("\n--- Review ---")
    print(sample_review)
    result = predict_sentiment(sample_review)
    print(f"\nPrediction: {result}")
