"""Basic smoke tests for the vectorization package."""
import numpy as np
import pytest

from vectorization import (
    get_vectorizer,
    SimpleTokenizer,
    SpacyTokenizer,
    WhitespaceTokenizer,
    normalize_vectors,
    cosine_similarity,
    find_similar_documents,
    build_vocabulary
)

# Test data
TEST_TEXTS = [
    "This is a test document",
    "Another test document here",
    "And a third test document"
]

@pytest.fixture
def tokenizer():
    return SimpleTokenizer()

@pytest.fixture
def vectorizer():
    return get_vectorizer('tfidf', config={'min_df': 1})

def test_tokenizer_basic(tokenizer):
    """Test basic tokenizer functionality."""
    tokens = tokenizer.tokenize("This is a test")
    assert len(tokens) > 0
    assert all(isinstance(t, str) for t in tokens)
    
def test_tokenizer_batch(tokenizer):
    """Test batch tokenization."""
    token_lists = tokenizer.batch_tokenize(TEST_TEXTS)
    assert len(token_lists) == len(TEST_TEXTS)
    assert all(len(tokens) > 0 for tokens in token_lists)

def test_vectorizer_basic(vectorizer):
    """Test basic vectorizer functionality."""
    vectors = vectorizer.fit_transform(TEST_TEXTS)
    assert isinstance(vectors, np.ndarray)
    assert vectors.shape[0] == len(TEST_TEXTS)
    assert vectors.shape[1] == len(vectorizer.vocabulary)

def test_vector_normalization():
    """Test vector normalization."""
    vectors = np.array([[1, 2, 3], [4, 5, 6]])
    normalized = normalize_vectors(vectors, norm='l2')
    
    # Check unit norm
    norms = np.linalg.norm(normalized, axis=1)
    assert np.allclose(norms, 1.0)

def test_cosine_similarity():
    """Test cosine similarity computation."""
    a = np.array([[1, 2, 3], [4, 5, 6]])
    b = np.array([[1, 2, 3], [1, 1, 1]])
    
    sim = cosine_similarity(a, b)
    assert sim.shape == (2, 2)
    assert np.all(sim >= -1) and np.all(sim <= 1)

def test_find_similar_documents():
    """Test similar document search."""
    vectors = np.array([
        [1, 0, 0],
        [0.9, 0.1, 0],
        [0, 1, 0],
        [0, 0, 1]
    ])
    
    query = np.array([1, 0, 0])
    similar = find_similar_documents(query, vectors, top_k=2)
    
    assert len(similar) == 2
    assert similar[0] == 0  # Most similar should be exact match
    assert similar[1] == 1  # Second most similar

def test_build_vocabulary():
    """Test vocabulary building."""
    vocab = build_vocabulary(
        TEST_TEXTS,
        tokenizer_name='simple',
        min_df=1
    )
    
    assert isinstance(vocab, dict)
    assert len(vocab) > 0
    assert all(isinstance(k, str) and isinstance(v, int) for k, v in vocab.items())

def test_different_vectorizers():
    """Test different vectorizer types."""
    texts = ["category A", "category B", "category A"]
    
    vectorizers = [
        ('bow', {}),
        ('tfidf', {'min_df': 1}),
        ('onehot', {})
    ]
    
    for name, config in vectorizers:
        vectorizer = get_vectorizer(name, config)
        vectors = vectorizer.fit_transform(texts)
        
        assert isinstance(vectors, np.ndarray)
        assert vectors.shape[0] == len(texts)
        assert len(vectorizer.vocabulary) > 0

def test_spacy_tokenizer():
    """Test SpaCy tokenizer functionality."""
    try:
        tokenizer = SpacyTokenizer()
        text = "Testing SpaCy's tokenization capabilities!"
        tokens = tokenizer.tokenize(text)
        assert len(tokens) > 0
    except ValueError as e:
        pytest.skip("SpaCy model not available")

def test_whitespace_tokenizer():
    """Test whitespace tokenizer."""
    tokenizer = WhitespaceTokenizer()
    text = "simple whitespace tokenization"
    tokens = tokenizer.tokenize(text)
    assert tokens == ['simple', 'whitespace', 'tokenization']
