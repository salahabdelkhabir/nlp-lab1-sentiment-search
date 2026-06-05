import pytest
import numpy as np
from src.config import VectorizerConfig
from src.vectorizers import BowVectorizer, TfidfVectorizer_, Bm25Vectorizer, get_vectorizer


TEXTS = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs are friends",
]


def test_bow_fit_transform():
    config = VectorizerConfig(method="bow", max_features=100, min_df=1, max_df=1.0)
    vec = BowVectorizer(config)
    X = vec.fit_transform(TEXTS)
    assert X.shape[0] == 3
    assert vec.vocabulary_size > 0


def test_tfidf_fit_transform():
    config = VectorizerConfig(method="tfidf", max_features=100, min_df=1, max_df=1.0)
    vec = TfidfVectorizer_(config)
    X = vec.fit_transform(TEXTS)
    assert X.shape[0] == 3


def test_bm25_fit_and_transform():
    config = VectorizerConfig(method="bm25", max_features=100, min_df=1, max_df=1.0)
    vec = Bm25Vectorizer(config)
    vec.fit(TEXTS)
    results = vec.transform("cat dog", top_k=2)
    assert len(results) <= 2
    for doc_id, score in results:
        assert score >= 0


def test_get_vectorizer_bow():
    config = VectorizerConfig(method="bow", max_features=100)
    vec = get_vectorizer(config)
    assert isinstance(vec, BowVectorizer)


def test_get_vectorizer_tfidf():
    config = VectorizerConfig(method="tfidf", max_features=100)
    vec = get_vectorizer(config)
    assert isinstance(vec, TfidfVectorizer_)


def test_get_vectorizer_bm25():
    config = VectorizerConfig(method="bm25", max_features=100)
    vec = get_vectorizer(config)
    assert isinstance(vec, Bm25Vectorizer)


def test_get_vectorizer_invalid():
    config = VectorizerConfig(method="invalid", max_features=100)
    with pytest.raises(ValueError):
        get_vectorizer(config)
