"""Utility module."""
from .text_utils import (
    get_vectorizer,
    normalize_vectors,
    cosine_similarity,
    find_similar_documents,
    build_vocabulary
)

__all__ = [
    'get_vectorizer',
    'normalize_vectors', 
    'cosine_similarity',
    'find_similar_documents',
    'build_vocabulary'
]
