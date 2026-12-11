# =============================================
# utils/preprocessor.py - NLP Preprocessing
# =============================================
# Fake News Detection Using Machine Learning
# Research Paper: Mogre (2026), AJOSR Vol.4 No.1
# =============================================
#
# RESEARCH PAPER PREPROCESSING STEPS:
#   "Text preprocessing involved converting all text to lowercase,
#    removing punctuation, stopwords, and special characters, and
#    applying lemmatization (using NLTK's WordNetLemmatizer).
#    Tokenization was performed using the default tokenizer."
#
# This module implements EXACTLY those steps.
# =============================================

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# =============================================
# NLTK DATA DOWNLOAD
# =============================================
def download_nltk_data():
    """Download required NLTK packages (only if not already present)."""
    packages = {
        'punkt_tab':  'tokenizers/punkt_tab',
        'stopwords':  'corpora/stopwords',
        'wordnet':    'corpora/wordnet',
        'omw-1.4':    'corpora/omw-1.4'
    }
    for pkg, path in packages.items():
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"[NLTK] Downloading '{pkg}' ...")
            nltk.download(pkg, quiet=True)


download_nltk_data()

# Initialize once, reuse for all articles (efficient)
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))


# =============================================
# INDIVIDUAL CLEANING FUNCTIONS
# =============================================

def to_lowercase(text):
    """
    Convert text to lowercase.

    VIVA: 'BREAKING' and 'breaking' = same word.
    Without this, they'd be different features.

    >>> to_lowercase("BREAKING NEWS")
    'breaking news'
    """
    return text.lower()


def remove_html_tags(text):
    """
    Remove HTML markup (<p>, <b>, <div>, etc.) and HTML entities (&amp;, &lt;, etc.).

    VIVA: Scraped articles may have HTML tags or entities.
    Regex <.*?> uses non-greedy matching (shortest match).
    """
    import html
    text = html.unescape(text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'&[a-zA-Z0-9#]+;', '', text)
    return text



def remove_urls(text):
    """
    Remove http/https and www URLs.

    VIVA: URLs don't help distinguish real vs fake news.

    >>> remove_urls("Visit https://reuters.com for more")
    'Visit  for more'
    """
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    return text


def remove_numbers(text):
    """
    Remove all digits.

    VIVA: Dates (2024), stats (53%) = noise for classification.

    >>> remove_numbers("In 2024, 53 percent voted")
    'In ,  percent voted'
    """
    return re.sub(r'\d+', '', text)


def remove_punctuation(text):
    """
    Remove all punctuation characters.

    VIVA: Punctuation doesn't carry meaning for classification.
    string.punctuation = !"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~

    >>> remove_punctuation("Hello, world!")
    'Hello world'
    """
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)


def remove_extra_whitespace(text):
    """
    Collapse multiple spaces into one, strip leading/trailing.

    >>> remove_extra_whitespace("  hello   world  ")
    'hello world'
    """
    return re.sub(r'\s+', ' ', text).strip()


def tokenize_text(text):
    """
    Split text into individual word tokens using NLTK.

    VIVA: NLTK word_tokenize handles contractions better
    than simple split() — e.g., "don't" -> ["do", "n't"].

    >>> tokenize_text("the president spoke today")
    ['the', 'president', 'spoke', 'today']
    """
    return word_tokenize(text)


def remove_stopwords(tokens):
    """
    Remove common English words that don't aid classification.

    VIVA: 'the', 'is', 'and' appear equally in real and fake
    articles — they provide no signal. NLTK has ~179 stopwords.
    We also remove tokens <= 2 chars (meaningless fragments).

    >>> remove_stopwords(['the', 'president', 'spoke', 'today'])
    ['president', 'spoke', 'today']
    """
    return [t for t in tokens if t not in stop_words and len(t) > 2]


from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

def stem_tokens(tokens):
    """
    Reduce words to root stems using PorterStemmer.

    >>> stem_tokens(['running', 'studies'])
    ['run', 'studi']
    """
    return [stemmer.stem(token) for token in tokens]


def lemmatize_tokens(tokens):
    """
    Reduce words to their base/dictionary form (lemma).

    VIVA: Lemmatization vs Stemming:
      Stemming  (Porter): 'studies' -> 'studi'  (NOT a real word)
      Lemmatize (WordNet): 'studies' -> 'study'  (real word!)
    Paper uses NLTK WordNetLemmatizer for accuracy.

    >>> lemmatize_tokens(['studies', 'countries', 'running'])
    ['study', 'country', 'running']
    """
    return [lemmatizer.lemmatize(token) for token in tokens]



# =============================================
# MAIN PIPELINE FUNCTION
# =============================================

def preprocess_text(text):
    """
    Complete text preprocessing pipeline (as per research paper).

    Pipeline:
      1. Lowercase
      2. Remove HTML tags
      3. Remove URLs
      4. Remove numbers
      5. Remove punctuation
      6. Remove extra whitespace
      7. Tokenize
      8. Remove stopwords
      9. Lemmatize (NLTK WordNet)
     10. Rejoin tokens -> string

    Parameters
    ----------
    text : str  Raw news article text

    Returns
    -------
    str  Cleaned, normalized text ready for TF-IDF

    VIVA NOTE
    ---------
    This SAME pipeline is applied during:
      - Training: preprocess_dataframe() calls this for all 44K articles
      - Prediction: predict() calls this for each new user input
    The vectorizer must see the SAME format both times.

    >>> preprocess_text("<p>The President spoke in 2024!</p>")
    'president spoke'
    """
    if not isinstance(text, str):
        return ''
    if not text.strip():
        return ''

    text = to_lowercase(text)
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_numbers(text)
    text = remove_punctuation(text)
    text = remove_extra_whitespace(text)

    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)

    return ' '.join(tokens)


class TextPreprocessor:
    """Class wrapper providing Object-Oriented access to the 7-step NLP pipeline."""

    def __init__(self):
        self.lemmatizer = lemmatizer
        self.stop_words = stop_words

    def to_lowercase(self, text):
        return to_lowercase(text)

    def remove_urls(self, text):
        return remove_urls(text)

    def remove_html_tags(self, text):
        return remove_html_tags(text)

    def remove_punctuation(self, text):
        return remove_punctuation(text)

    def remove_stopwords(self, tokens):
        return remove_stopwords(tokens)

    def apply_stemming(self, tokens):
        return stem_tokens(tokens)

    def apply_lemmatization(self, tokens):
        return lemmatize_tokens(tokens)

    def clean_text(self, text):
        return preprocess_text(text)



def preprocess_dataframe(df, text_column='content'):
    """
    Apply preprocess_text() to an entire DataFrame column.

    Parameters
    ----------
    df          : pd.DataFrame
    text_column : str  Column to preprocess

    Returns
    -------
    pd.DataFrame  with new 'cleaned_content' column

    VIVA NOTE
    ---------
    Uses pandas .apply() for clean, Pythonic iteration.
    Prints progress every 5000 articles so user can
    see it's working (44K articles takes ~3-5 minutes).
    """
    import time

    print(f"\n[INFO] Preprocessing {len(df):,} articles ...")
    print("  -> This takes 3-5 minutes on a standard laptop.")
    start = time.time()
    total = len(df)
    done  = [0]

    def _process(text):
        done[0] += 1
        if done[0] % 5000 == 0 or done[0] == total:
            pct = done[0] / total * 100
            print(f"  -> {done[0]:,}/{total:,} ({pct:.1f}%) - {time.time()-start:.1f}s elapsed")
        return preprocess_text(text)

    df = df.copy()
    df['cleaned_content'] = df[text_column].apply(_process)

    # Remove articles that became empty after cleaning
    before = len(df)
    df = df[df['cleaned_content'].str.len() > 0]
    removed = before - len(df)
    if removed > 0:
        print(f"  -> Removed {removed} empty articles after preprocessing")

    print(f"\n[INFO] Preprocessing done in {time.time()-start:.1f}s")
    print(f"  -> Sample before: {df.iloc[0][text_column][:100]}...")
    print(f"  -> Sample after : {df.iloc[0]['cleaned_content'][:100]}...")

    return df
