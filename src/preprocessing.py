import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer

def clean(text):
    """Remove HTML tags from text."""
    cleaned = re.compile(r'<.*?>')
    return re.sub(cleaned, '', text)

def is_special(text):
    """Remove special characters, converting them to spaces."""
    rem = ''
    for i in text:
        if i.isalnum():
            rem = rem + i
        else:
            rem = rem + ' '
    return rem

def to_lower(text):
    """Convert text to lowercase."""
    return text.lower()

def rem_stopwords(text):
    """Remove standard English stopwords."""
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    return [w for w in words if w not in stop_words]

def stem_txt(text):
    """Stem words using SnowballStemmer."""
    ss = SnowballStemmer('english')
    return " ".join([ss.stem(w) for w in text])

def preprocess_pipeline(text):
    """
    Apply full preprocessing pipeline:
    clean -> remove special chars -> lower -> remove stopwords -> stem
    """
    text = clean(text)
    text = is_special(text)
    text = to_lower(text)
    # Tokenize and remove stopwords returns a list
    words_list = rem_stopwords(text)
    # Stemming joins it back to a string
    return stem_txt(words_list)
