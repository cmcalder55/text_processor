"""Concrete tokenizer implementations."""
import re
from typing import List, Optional, Dict, Any

import spacy
from spacy.language import Language

from ..base import BaseTokenizer, TokenizerRegistry

@TokenizerRegistry.register('simple')
class SimpleTokenizer(BaseTokenizer):
    """A simple regex-based tokenizer."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.pattern = self.config.get('pattern', r'\w+')
        
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text using regex pattern.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        return re.findall(self.pattern, text.lower())

@TokenizerRegistry.register('spacy')
class SpacyTokenizer(BaseTokenizer):
    """Tokenizer using SpaCy's pipeline."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.model_name = self.config.get('model', 'en_core_web_sm')
        self.lemmatize = self.config.get('lemmatize', False)
        self.remove_stopwords = self.config.get('remove_stopwords', False) 
        self.remove_punct = self.config.get('remove_punct', True)
        
        try:
            self.nlp = spacy.load(self.model_name)
        except OSError:
            raise ValueError(f"SpaCy model '{self.model_name}' not found. Please install it with:\npython -m spacy download {self.model_name}")
            
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text using SpaCy.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        doc = self.nlp(text)
        
        tokens = []
        for token in doc:
            if self.remove_punct and token.is_punct:
                continue
            if self.remove_stopwords and token.is_stop:
                continue
                
            if self.lemmatize:
                token_text = token.lemma_
            else:
                token_text = token.text
                
            tokens.append(token_text.lower())
            
        return tokens
        
@TokenizerRegistry.register('whitespace')
class WhitespaceTokenizer(BaseTokenizer):
    """Simple whitespace-based tokenizer."""
    
    def tokenize(self, text: str) -> List[str]:
        """Split text on whitespace.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        return text.lower().split()
