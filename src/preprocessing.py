"""
Enhanced text preprocessing module for sentiment analysis.
Includes lemmatization, contraction expansion, and configurable preprocessing steps.
"""
import re
from typing import List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from config import PREPROCESSING_CONFIG, CONTRACTIONS

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

# Initialize lemmatizer and stemmer
lemmatizer = WordNetLemmatizer()
stemmer = SnowballStemmer('english')
stop_words = set(stopwords.words('english'))

def remove_html(text: str) -> str:
    """Remove HTML tags from text."""
    html_pattern = re.compile(r'<.*?>')
    return re.sub(html_pattern, '', text)

def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return re.sub(url_pattern, '', text)

def remove_emails(text: str) -> str:
    """Remove email addresses from text."""
    email_pattern = re.compile(r'\S+@\S+')
    return re.sub(email_pattern, '', text)

def expand_contractions(text: str) -> str:
    """Expand contractions in text (e.g., don't -> do not)."""
    # Create pattern for all contractions
    contractions_pattern = re.compile('({})'.format('|'.join(CONTRACTIONS.keys())), 
                                     flags=re.IGNORECASE|re.DOTALL)
    
    def replace_contraction(match):
        contraction = match.group(0).lower()
        return CONTRACTIONS.get(contraction, contraction)
    
    return contractions_pattern.sub(replace_contraction, text)

def remove_special_chars(text: str) -> str:
    """Remove special characters, keeping only alphanumeric and spaces."""
    # Keep only letters, numbers, and spaces
    return re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

def remove_numbers(text: str) -> str:
    """Remove numbers from text."""
    return re.sub(r'\d+', '', text)

def remove_extra_whitespace(text: str) -> str:
    """Remove extra whitespace and normalize spacing."""
    return ' '.join(text.split())

def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()

def tokenize(text: str) -> List[str]:
    """Tokenize text into words."""
    return word_tokenize(text)

def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove stopwords from token list."""
    return [word for word in tokens if word not in stop_words]

def filter_short_words(tokens: List[str], min_length: int = 2) -> List[str]:
    """Remove words shorter than min_length."""
    return [word for word in tokens if len(word) >= min_length]

def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatize tokens using WordNet lemmatizer."""
    return [lemmatizer.lemmatize(word) for word in tokens]

def stem_tokens(tokens: List[str]) -> List[str]:
    """Stem tokens using Snowball stemmer."""
    return [stemmer.stem(word) for word in tokens]

def preprocess_text(text: str, config: dict = None) -> str:
    """
    Apply full preprocessing pipeline with configurable steps.
    
    Args:
        text: Input text to preprocess
        config: Configuration dictionary (uses default if None)
    
    Returns:
        Preprocessed text as string
    """
    if config is None:
        config = PREPROCESSING_CONFIG
    
    # Step 1: Remove HTML tags
    if config.get('remove_html', True):
        text = remove_html(text)
    
    # Step 2: Remove URLs
    if config.get('remove_urls', True):
        text = remove_urls(text)
    
    # Step 3: Remove emails
    if config.get('remove_emails', True):
        text = remove_emails(text)
    
    # Step 4: Expand contractions
    if config.get('expand_contractions', True):
        text = expand_contractions(text)
    
    # Step 5: Remove special characters
    if config.get('remove_special_chars', True):
        text = remove_special_chars(text)
    
    # Step 6: Remove numbers (optional)
    if config.get('remove_numbers', False):
        text = remove_numbers(text)
    
    # Step 7: Convert to lowercase
    if config.get('convert_lowercase', True):
        text = to_lowercase(text)
    
    # Step 8: Remove extra whitespace
    text = remove_extra_whitespace(text)
    
    # Step 9: Tokenize
    tokens = tokenize(text)
    
    # Step 10: Remove stopwords
    if config.get('remove_stopwords', True):
        tokens = remove_stopwords(tokens)
    
    # Step 11: Filter short words
    min_length = config.get('min_word_length', 2)
    tokens = filter_short_words(tokens, min_length)
    
    # Step 12: Lemmatize or stem
    if config.get('use_lemmatization', True):
        tokens = lemmatize_tokens(tokens)
    else:
        tokens = stem_tokens(tokens)
    
    # Join tokens back into string
    return ' '.join(tokens)

# Backward compatibility with old preprocessing pipeline
def clean(text: str) -> str:
    """Remove HTML tags from text. (Legacy function)"""
    return remove_html(text)

def is_special(text: str) -> str:
    """Remove special characters. (Legacy function)"""
    return remove_special_chars(text)

def to_lower(text: str) -> str:
    """Convert text to lowercase. (Legacy function)"""
    return to_lowercase(text)

def rem_stopwords(text: str) -> List[str]:
    """Remove stopwords. (Legacy function)"""
    tokens = tokenize(text)
    return remove_stopwords(tokens)

def stem_txt(tokens: List[str]) -> str:
    """Stem tokens. (Legacy function)"""
    return ' '.join(stem_tokens(tokens))

def preprocess_pipeline(text: str) -> str:
    """
    Legacy preprocessing pipeline for backward compatibility.
    Uses the new preprocess_text function with default config.
    """
    return preprocess_text(text)
