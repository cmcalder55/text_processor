"""Utility functions for text vectorization."""
from typing import List, Dict, Any, Optional, Union, Literal
import numpy as np
from sklearn.preprocessing import normalize as sklearn_normalize

from ..base import BaseVectorizer, VectorizerRegistry
from ..tokenizers.implementations import SimpleTokenizer, SpacyTokenizer, WhitespaceTokenizer

TOKENIZER_REGISTRY = {
    'simple': SimpleTokenizer,
    'spacy': SpacyTokenizer,
    'whitespace': WhitespaceTokenizer
}

def get_vectorizer(name: str, config: Optional[Dict[str, Any]] = None) -> BaseVectorizer:
    """Get a vectorizer instance by name.
    
    Args:
        name: Name of the registered vectorizer
        config: Optional configuration dictionary
        
    Returns:
        A configured vectorizer instance
        
    Raises:
        KeyError: If vectorizer name is not found
    """
    vectorizer_cls = VectorizerRegistry.get(name)
    return vectorizer_cls(config)
    
def normalize_vectors(vectors: np.ndarray, 
                     norm: Literal['l1', 'l2', 'max'] = 'l2',
                     axis: int = 1) -> np.ndarray:
    """Normalize document vectors.
    
    Args:
        vectors: Document vectors to normalize
        norm: Normalization type ('l1', 'l2', or 'max')
        axis: Axis along which to normalize
        
    Returns:
        Normalized vectors
    """
    return sklearn_normalize(vectors, norm=norm, axis=axis)
    
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between two sets of vectors.
    
    Args:
        a: First set of vectors
        b: Second set of vectors
        
    Returns:
        Similarity matrix
    """
    a_norm = normalize_vectors(a)
    b_norm = normalize_vectors(b)
    return np.dot(a_norm, b_norm.T)

def find_similar_documents(query_vector: np.ndarray, 
                         doc_vectors: np.ndarray,
                         top_k: int = 5) -> List[int]:
    """Find most similar documents to a query vector.
    
    Args:
        query_vector: Query vector
        doc_vectors: Document vectors to search
        top_k: Number of similar documents to return
        
    Returns:
        Indices of top-k most similar documents
    """
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
        
    similarities = cosine_similarity(query_vector, doc_vectors)[0]
    return similarities.argsort()[-top_k:][::-1]

def build_vocabulary(texts: List[str], 
                    tokenizer_name: str = 'simple',
                    tokenizer_config: Optional[Dict[str, Any]] = None,
                    min_df: Union[int, float] = 1,
                    max_df: Union[int, float] = 1.0) -> Dict[str, int]:
    """Build a vocabulary from texts.
    
    Args:
        texts: List of text documents
        tokenizer_name: Name of tokenizer to use
        tokenizer_config: Optional tokenizer configuration
        min_df: Minimum document frequency
        max_df: Maximum document frequency
        
    Returns:
        Vocabulary mapping tokens to indices
    """
    tokenizer_cls = TOKENIZER_REGISTRY.get(tokenizer_name)
    if not tokenizer_cls:
        raise ValueError(f"Unknown tokenizer: {tokenizer_name}")
    tokenizer = tokenizer_cls(tokenizer_config)
    
    # Get document frequencies
    doc_freqs = {}
    n_docs = len(texts)
    
    for text in texts:
        tokens = set(tokenizer.tokenize(text))  # Unique tokens per doc
        for token in tokens:
            doc_freqs[token] = doc_freqs.get(token, 0) + 1
            
    # Convert relative frequencies if needed
    min_docs = min_df if isinstance(min_df, int) else int(min_df * n_docs)
    max_docs = max_df if isinstance(max_df, int) else int(max_df * n_docs)
    
    # Build vocabulary
    vocabulary = {}
    idx = 0
    for token, freq in doc_freqs.items():
        if min_docs <= freq <= max_docs:
            vocabulary[token] = idx
            idx += 1
            
    return vocabulary
