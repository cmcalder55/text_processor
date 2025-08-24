"""Base abstractions for text vectorization."""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any
import numpy as np

class BaseVectorizer(ABC):
    """Abstract base class for all vectorizers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the vectorizer with optional configuration.
        
        Args:
            config: Optional configuration dictionary with vectorizer-specific settings
        """
        self.config = config or {}
        self.vocabulary_ = None
        self.fitted = False
    
    @abstractmethod
    def fit(self, texts: List[str]) -> 'BaseVectorizer':
        """Fit the vectorizer to a corpus of texts.
        
        Args:
            texts: List of text documents to fit on
            
        Returns:
            self: The fitted vectorizer instance
        """
        pass
    
    @abstractmethod
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts into vector representations.
        
        Args:
            texts: List of text documents to transform
            
        Returns:
            Document vectors as a numpy array
        """
        pass
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit to data, then transform it.
        
        Args:
            texts: List of text documents to fit and transform
            
        Returns:
            Document vectors as a numpy array
        """
        return self.fit(texts).transform(texts)
    
    @property
    def vocabulary(self) -> Optional[Dict[str, int]]:
        """Get the fitted vocabulary mapping."""
        return self.vocabulary_

class VectorizerRegistry:
    """Registry for vectorizer implementations."""
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str):
        """Decorator to register a vectorizer class.
        
        Args:
            name: Unique name for the vectorizer
        """
        def wrapper(wrapped_cls):
            if name in cls._registry:
                raise ValueError(f"Vectorizer '{name}' already registered")
            cls._registry[name] = wrapped_cls
            return wrapped_cls
        return wrapper
    
    @classmethod
    def get(cls, name: str) -> type:
        """Get a vectorizer class by name.
        
        Args:
            name: Name of the registered vectorizer
            
        Returns:
            The vectorizer class
            
        Raises:
            KeyError: If vectorizer is not found
        """
        if name not in cls._registry:
            raise KeyError(f"Vectorizer '{name}' not found")
        return cls._registry[name]
    
    @classmethod
    def list_vectorizers(cls) -> List[str]:
        """List all registered vectorizers.
        
        Returns:
            List of registered vectorizer names
        """
        return list(cls._registry.keys())
