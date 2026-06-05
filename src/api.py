"""FastAPI service for sentiment classification and search."""

import os
import logging
from contextlib import asynccontextmanager
from typing import List, Optional, Dict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import AMAZON_CONFIG, SENTIMENT140_CONFIG, AppConfig
from src.model_store import load_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    dataset: str = Field("amazon", pattern="^(amazon|sentiment140)$")


class PredictResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(10, ge=1, le=100)
    sentiment_filter: Optional[str] = Field(None, pattern="^(positive|negative|neutral)?$")


class SearchResultItem(BaseModel):
    text: str
    sentiment: str
    score: float
    doc_id: int


class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: List[SearchResultItem]


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    pipelines_loaded: List[str]


_pipelines: dict = {}


def _get_config(dataset: str) -> AppConfig:
    if dataset == "amazon":
        return AMAZON_CONFIG
    elif dataset == "sentiment140":
        return SENTIMENT140_CONFIG
    raise ValueError(f"Unknown dataset: {dataset}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading pipelines from saved models...")
    for name in ["amazon", "sentiment140"]:
        config = _get_config(name)
        pipe = load_pipeline(config)
        if pipe:
            _pipelines[name] = pipe
            logger.info(f"  Loaded {name} pipeline ({len(pipe['df'])} docs)")
        else:
            logger.warning(f"  No saved model for {name}. Train first: python -m src.pipeline train_{name}")
    logger.info(f"Pipelines loaded: {list(_pipelines.keys())}")
    yield


app = FastAPI(
    title="NLP Sentiment & Search API",
    description="Sentiment classification and BM25 search engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        pipelines_loaded=list(_pipelines.keys()),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    pipe = _pipelines.get(req.dataset)
    if pipe is None:
        raise HTTPException(503, f"Pipeline '{req.dataset}' not loaded. Train it first.")

    # Preprocess input text the same way as training
    config = _get_config(req.dataset)
    from src.preprocessing import TextPreprocessor
    preprocessor = TextPreprocessor(config.preprocessing)
    clean = preprocessor.process(
        req.text,
        strip_handles=config.dataset.strip_handles,
        strip_urls=config.dataset.strip_urls,
        expand_contractions=config.dataset.expand_contractions,
    )
    if not clean:
        raise HTTPException(400, "Text is empty after preprocessing")

    X = pipe["vectorizer"].transform([clean])
    pred = pipe["classifier"].predict(X)[0]
    probs = pipe["classifier"].predict_proba(X)[0]
    classes = pipe["classifier"].classes_
    prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
    confidence = float(np.max(probs))

    return PredictResponse(
        text=req.text,
        sentiment=str(pred),
        confidence=confidence,
        probabilities=prob_dict,
    )


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    pipe = _pipelines.get("amazon")
    if pipe is None:
        raise HTTPException(503, "Search pipeline not loaded. Train it first.")

    results = pipe["search_engine"].search(
        query=req.query,
        top_k=req.top_k,
        sentiment_filter=req.sentiment_filter,
    )

    items = []
    for r in results:
        items.append(SearchResultItem(
            text=str(r.get("clean_text", r.get("text", ""))),
            sentiment=str(r.get("sentiment", "")),
            score=float(r.get("_score", 0)),
            doc_id=int(r.get("_doc_id", -1)),
        ))

    return SearchResponse(
        query=req.query,
        total_results=len(items),
        results=items,
    )
