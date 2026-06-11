import pytest
from fastapi.testclient import TestClient
from src.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_no_key_when_not_required(client):
    """When API_KEY is not set, health should work without a key."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_no_text(client):
    resp = client.post("/predict", json={"text": "", "dataset": "amazon"})
    assert resp.status_code == 422


def test_predict_503_when_not_trained(client):
    """No pipeline loaded → 503, not a crash."""
    resp = client.post("/predict", json={"text": "good product", "dataset": "amazon"})
    assert resp.status_code == 503


def test_predict_batch_empty(client):
    resp = client.post("/predict_batch", json={"texts": [], "dataset": "amazon"})
    assert resp.status_code == 422


def test_predict_batch_too_many(client):
    texts = ["a"] * 101
    resp = client.post("/predict_batch", json={"texts": texts, "dataset": "amazon"})
    assert resp.status_code == 422


def test_predict_batch_503_when_not_trained(client):
    resp = client.post("/predict_batch", json={"texts": ["good", "bad"], "dataset": "amazon"})
    assert resp.status_code == 503


def test_search_invalid_top_k(client):
    resp = client.post("/search", json={"query": "test", "top_k": 0})
    assert resp.status_code == 422


def test_search_invalid_sentiment(client):
    resp = client.post("/search", json={"query": "test", "sentiment_filter": "invalid"})
    assert resp.status_code == 422


def test_predict_invalid_dataset(client):
    resp = client.post("/predict", json={"text": "hello", "dataset": "invalid"})
    assert resp.status_code == 422
