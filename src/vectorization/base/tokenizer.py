"""Base abstractions for text tokenization."""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any

class BaseTokenizer(ABC):
    """Abstract base class for text tokenizers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the tokenizer with optional configuration.
        
        Args:
            config: Optional configuration dictionary with tokenizer-specific settings
        """
        self.config = config or {}
        self.vocabulary_ = None
    
    @abstractmethod
    def tokenize(self, text: str) -> List[str]:
        """Tokenize a text string into a list of tokens.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        pass
    
    def batch_tokenize(self, texts: List[str]) -> List[List[str]]:
        """Tokenize a batch of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of token lists
        """
        return [self.tokenize(text) for text in texts]
    
    @property 
    def vocabulary(self) -> Optional[Dict[str, int]]:
        """Get the tokenizer's vocabulary if one exists."""
        return self.vocabulary_

class TokenizerRegistry:
    """Registry for tokenizer implementations."""
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str):
        """Decorator to register a tokenizer class.
        
        Args:
            name: Unique name for the tokenizer
        """
        def wrapper(wrapped_cls):
            if name in cls._registry:
                raise ValueError(f"Tokenizer '{name}' already registered")
            cls._registry[name] = wrapped_cls
            return wrapped_cls
        return wrapper
    
    @classmethod
    def get(cls, name: str) -> type:
        """Get a tokenizer class by name.
        
        Args:
            name: Name of the registered tokenizer
            
        Returns:
            The tokenizer class
            
        Raises:
            KeyError: If tokenizer is not found
        """
        if name not in cls._registry:
            raise KeyError(f"Tokenizer '{name}' not found")
        return cls._registry[name]
    
    @classmethod
    def list_tokenizers(cls) -> List[str]:
        """List all registered tokenizers.
        
        Returns:
            List of registered tokenizer names
        """
        return list(cls._registry.keys())
