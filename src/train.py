import numpy as np
import pandas as pd
import pickle
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score
from preprocessing import preprocess_pipeline

# Ensure NLTK data is available
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

def train_model():
    print("Loading dataset...")
    # Using the detected filename
    data = pd.read_csv(r'c:/Users/FARAZ KHAN/Desktop/DEKSTOP/PROJECTS/Other_Projects/Sentiment_Analysis/IMDB-Dataset.csv')
    
    # Label Encoding
    print("Encoding labels...")
    data.replace({'sentiment': {'positive': 1, 'negative': 0}}, inplace=True)
    
    # Preprocessing
    print("Preprocessing reviews (this may take a while)...")
    
    # Check for test mode
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        print("Running in TEST mode (100 rows)...")
        data = data.head(100)

    # Optimization: using apply directly
    data['review'] = data['review'].apply(preprocess_pipeline)
    
    # Bag of Words
    print("Creating Bag of Words...")
    cv = CountVectorizer(max_features=1000)
    X = cv.fit_transform(data.review).toarray()
    y = np.array(data.sentiment.values)
    
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    # Train Test Split
    print("Splitting data...")
    trainx, testx, trainy, testy = train_test_split(X, y, test_size=0.2, random_state=9)
    
    # Model Initialization
    gnb = GaussianNB()
    mnb = MultinomialNB(alpha=1.0, fit_prior=True)
    bnb = BernoulliNB(alpha=1.0, fit_prior=True)
    
    # Training
    print("Training models...")
    gnb.fit(trainx, trainy)
    mnb.fit(trainx, trainy)
    bnb.fit(trainx, trainy)
    
    # Prediction & Evaluation
    print("Evaluating models...")
    ypg = gnb.predict(testx)
    ypm = mnb.predict(testx)
    ypb = bnb.predict(testx)
    
    acc_gnb = accuracy_score(testy, ypg)
    acc_mnb = accuracy_score(testy, ypm)
    acc_bnb = accuracy_score(testy, ypb)
    
    print(f"GaussianNB Accuracy: {acc_gnb}")
    print(f"MultinomialNB Accuracy: {acc_mnb}")
    print(f"BernoulliNB Accuracy: {acc_bnb}")
    
    # Saving best model (BernoulliNB usually performs best on binary text data)
    print("Saving BernoulliNB model and vocabulary...")
    import os
    os.makedirs('../models', exist_ok=True)
    pickle.dump(bnb, open('../models/model1.pkl', 'wb'))
    pickle.dump(cv.vocabulary_, open('../models/bow.pkl', 'wb'))
    print("Done.")

if __name__ == "__main__":
    train_model()
