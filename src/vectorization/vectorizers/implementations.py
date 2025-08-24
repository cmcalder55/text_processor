"""Concrete vectorizer implementations."""
from collections import Counter
from typing import List, Dict, Optional, Any, cast
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer as SklearnTfidfVectorizer

from ..base import BaseVectorizer, VectorizerRegistry
from ..tokenizers import SimpleTokenizer

@VectorizerRegistry.register('bow')
class BagOfWordsVectorizer(BaseVectorizer):
    """Bag of Words vectorizer implementation."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.tokenizer = self.config.get('tokenizer', SimpleTokenizer())
        self.min_df = self.config.get('min_df', 1)
        self.max_df = self.config.get('max_df', 1.0)
        self.vocabulary_: Dict[str, int] = {}
        self.document_counts_: Optional[Counter] = None
        
    def fit(self, texts: List[str]) -> 'BagOfWordsVectorizer':
        """Fit the vectorizer by building vocabulary.
        
        Args:
            texts: List of text documents
            
        Returns:
            self: Fitted vectorizer instance
        """
        # Get all tokens
        all_tokens = []
        doc_counts = Counter()
        
        for text in texts:
            tokens = self.tokenizer.tokenize(text)
            doc_tokens = set(tokens)  # Unique tokens in doc
            doc_counts.update(doc_tokens)
            all_tokens.extend(tokens)
            
        n_docs = len(texts)
        
        # Filter by document frequency
        min_docs = self.min_df if isinstance(self.min_df, int) else int(self.min_df * n_docs)
        max_docs = self.max_df if isinstance(self.max_df, int) else int(self.max_df * n_docs)
        
        # Build vocabulary
        vocabulary = {}
        idx = 0
        for token, count in doc_counts.items():
            if min_docs <= count <= max_docs:
                vocabulary[token] = idx
                idx += 1
                
        self.vocabulary_ = vocabulary
        self.document_counts_ = doc_counts
        self.fitted = True
        
        return self
        
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts into BOW vectors.
        
        Args:
            texts: List of text documents
            
        Returns:
            Document vectors as a sparse array
        """
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transform")
            
        n_docs = len(texts)
        n_features = len(self.vocabulary_)
        X = np.zeros((n_docs, n_features))
        
        for idx, text in enumerate(texts):
            tokens = self.tokenizer.tokenize(text)
            counts = Counter(tokens)
            
            for token, count in counts.items():
                if token in self.vocabulary_:
                    feature_idx = self.vocabulary_[token]
                    X[idx, feature_idx] = count
                    
        return X

@VectorizerRegistry.register('tfidf')  
class TfidfVectorizer(BaseVectorizer):
    """TF-IDF vectorizer implementation using scikit-learn."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.tokenizer = self.config.get('tokenizer', SimpleTokenizer())
        
        # Configure sklearn TfidfVectorizer
        tfidf_config = {
            'min_df': self.config.get('min_df', 1),
            'max_df': self.config.get('max_df', 1.0),
            'ngram_range': self.config.get('ngram_range', (1, 1)),
            'norm': self.config.get('norm', 'l2'),
            'use_idf': self.config.get('use_idf', True)
        }
        
        self._vectorizer = SklearnTfidfVectorizer(
            tokenizer=self.tokenizer.tokenize,
            **tfidf_config
        )
        
    def fit(self, texts: List[str]) -> 'TfidfVectorizer':
        """Fit the vectorizer to texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            self: Fitted vectorizer instance
        """
        self._vectorizer.fit(texts)
        self.vocabulary_ = cast(Dict[str, int], self._vectorizer.vocabulary_)
        self.fitted = True
        return self
        
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts into TF-IDF vectors.
        
        Args:
            texts: List of text documents
            
        Returns:
            Document vectors as a numpy array
        """
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        result = self._vectorizer.transform(texts)
        return result.toarray() if sparse.issparse(result) else result

@VectorizerRegistry.register('onehot')
class OneHotVectorizer(BaseVectorizer):
    """One-hot encoding vectorizer for categorical text data."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.handle_unknown = self.config.get('handle_unknown', 'ignore')
        self.sparse = self.config.get('sparse', False)
        self.vocabulary_: Dict[str, int] = {}
        
    def fit(self, texts: List[str]) -> 'OneHotVectorizer':
        """Fit the vectorizer by determining unique categories.
        
        Args:
            texts: List of text categories
            
        Returns:
            self: Fitted vectorizer instance
        """
        unique_categories = sorted(set(texts))
        self.vocabulary_ = {cat: idx for idx, cat in enumerate(unique_categories)}
        self.fitted = True
        return self
        
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform categories into one-hot vectors.
        
        Args:
            texts: List of text categories
            
        Returns:
            One-hot encoded vectors as a numpy array
        """
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transform")
            
        n_samples = len(texts)
        n_features = len(self.vocabulary_)
        X = np.zeros((n_samples, n_features))
        
        for idx, category in enumerate(texts):
            if category in self.vocabulary_:
                feature_idx = self.vocabulary_[category]
                X[idx, feature_idx] = 1
            elif self.handle_unknown == 'error':
                raise ValueError(f"Unknown category: {category}")
                
        return sparse.csr_matrix(X) if self.sparse else X
