import pytest
import pandas as pd
from src.config import SearchConfig
from src.search_engine import SearchEngine


@pytest.fixture
def search_engine():
    df = pd.DataFrame({
        "text": [
            "i love this product",
            "this is terrible",
            "amazing quality and fast shipping",
            "worst purchase ever do not buy",
            "great value for money",
        ],
        "sentiment": [
            "positive", "negative", "positive", "negative", "positive",
        ],
    })
    engine = SearchEngine(SearchConfig(top_k=5))
    engine.build_index(df, text_column="text", sentiment_column="sentiment")
    return engine


def test_search_returns_results(search_engine):
    results = search_engine.search("great product", top_k=3)
    assert len(results) <= 3
    assert len(results) > 0
    for r in results:
        assert "_score" in r
        assert "_doc_id" in r


def test_search_sentiment_filter_positive(search_engine):
    results = search_engine.search("product", sentiment_filter="positive")
    for r in results:
        assert r["sentiment"] == "positive"


def test_search_sentiment_filter_negative(search_engine):
    results = search_engine.search("product", sentiment_filter="negative")
    for r in results:
        assert r["sentiment"] == "negative"


def test_search_empty_query(search_engine):
    results = search_engine.search("", top_k=3)
    assert len(results) == 0


def test_search_top_k_respected(search_engine):
    results = search_engine.search("product", top_k=2)
    assert len(results) <= 2
