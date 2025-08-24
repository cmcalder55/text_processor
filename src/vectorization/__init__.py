"""Text vectorization package.

This package provides tools for converting text into numerical vectors using various methods:
- Bag of Words (BoW)
- Term Frequency-Inverse Document Frequency (TF-IDF)
- One-hot encoding
- And more...

Example:
    >>> from vectorization import get_vectorizer
    >>> vectorizer = get_vectorizer('tfidf', config={'min_df': 2})
    >>> texts = ['some example text', 'another example']
    >>> vectors = vectorizer.fit_transform(texts)
"""

from .base import BaseVectorizer, VectorizerRegistry, BaseTokenizer
from .tokenizers import SimpleTokenizer, SpacyTokenizer, WhitespaceTokenizer
from .vectorizers import BagOfWordsVectorizer, TfidfVectorizer, OneHotVectorizer
from .utils import (
    get_vectorizer,
    normalize_vectors,
    cosine_similarity,
    find_similar_documents,
    build_vocabulary
)

__version__ = '0.1.0'

__all__ = [
    # Base classes
    'BaseVectorizer',
    'BaseTokenizer',
    'VectorizerRegistry',
    
    # Tokenizers
    'SimpleTokenizer',
    'SpacyTokenizer',
    'WhitespaceTokenizer',
    
    # Vectorizers
    'BagOfWordsVectorizer',
    'TfidfVectorizer',
    'OneHotVectorizer',
    
    # Utilities
    'get_vectorizer',
    'normalize_vectors',
    'cosine_similarity',
    'find_similar_documents',
    'build_vocabulary'
]
