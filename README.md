# Text Vectorization Package

A clean and modular Python package for converting text into numerical vectors using various methods.

## Features

- Multiple vectorization methods:
  - Bag of Words (BoW)
  - Term Frequency-Inverse Document Frequency (TF-IDF)
  - One-hot encoding
- Flexible tokenization options:
  - Simple regex-based tokenizer
  - SpaCy tokenizer with advanced NLP features
  - Whitespace tokenizer
- Utility functions for:
  - Vector normalization
  - Cosine similarity computation
  - Similar document search
  - Vocabulary building

## Installation

```bash
pip install .  # Install basic package
pip install .[test]  # Install with test dependencies
```

## Usage

Basic usage example:

```python
from vectorization import get_vectorizer

# Create a TF-IDF vectorizer
vectorizer = get_vectorizer('tfidf', config={
    'min_df': 2,
    'max_df': 0.8
})

# Transform texts to vectors
texts = [
    "This is a sample document",
    "Another example document",
    "And a third one"
]
vectors = vectorizer.fit_transform(texts)

# Get vocabulary
print(vectorizer.vocabulary)
```

Using different tokenizers:

```python
from vectorization import SpacyTokenizer

# Create a SpaCy tokenizer with custom settings
tokenizer = SpacyTokenizer(config={
    'lemmatize': True,
    'remove_stopwords': True
})

# Tokenize text
tokens = tokenizer.tokenize("Some example text to tokenize!")
```

Finding similar documents:

```python
from vectorization import find_similar_documents

# Find top-3 most similar documents
query_vector = vectors[0]  # Use first document as query
similar_indices = find_similar_documents(query_vector, vectors, top_k=3)
```

## Development

To run tests:

```bash
pytest tests/
```

## License

MIT
