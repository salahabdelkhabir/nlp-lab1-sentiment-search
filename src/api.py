"""FastAPI service for sentiment classification and search."""

import os
import logging
from contextlib import asynccontextmanager
from typing import List, Optional, Dict

import numpy as np
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.config import AMAZON_CONFIG, SENTIMENT140_CONFIG, AppConfig
from src.model_store import load_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

API_KEY = os.getenv("API_KEY", "")
RATE_LIMIT = os.getenv("RATE_LIMIT", "60/minute")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Depends(api_key_header)):
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return api_key


# --- Schemas ---

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    dataset: str = Field("amazon", pattern="^(amazon|sentiment140)$")


class PredictResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]


class PredictBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100)
    dataset: str = Field("amazon", pattern="^(amazon|sentiment140)$")


class PredictBatchResponse(BaseModel):
    results: List[PredictResponse]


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
_predictors: dict = {}


def _get_config(dataset: str) -> AppConfig:
    if dataset == "amazon":
        return AMAZON_CONFIG
    elif dataset == "sentiment140":
        return SENTIMENT140_CONFIG
    raise ValueError(f"Unknown dataset: {dataset}")


def _build_predictor(config: AppConfig, pipe: dict):
    """Build a reusable prediction callable for a pipeline."""
    from src.preprocessing import TextPreprocessor

    preprocessor = TextPreprocessor(config.preprocessing)

    def predict_one(text: str) -> dict:
        clean = preprocessor.process(
            text,
            strip_handles=config.dataset.strip_handles,
            strip_urls=config.dataset.strip_urls,
            expand_contractions=config.dataset.expand_contractions,
        )
        if not clean:
            raise HTTPException(400, f"Text is empty after preprocessing: {text[:50]!r}")

        X = pipe["vectorizer"].transform([clean])
        pred = pipe["classifier"].predict(X)[0]
        probs = pipe["classifier"].predict_proba(X)[0]
        classes = pipe["classifier"].classes_
        prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
        confidence = float(np.max(probs))

        return {
            "text": text,
            "sentiment": str(pred),
            "confidence": confidence,
            "probabilities": prob_dict,
        }

    return predict_one


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading pipelines from saved models...")
    for name in ["amazon", "sentiment140"]:
        config = _get_config(name)
        pipe = load_pipeline(config)
        if pipe:
            _pipelines[name] = pipe
            _predictors[name] = _build_predictor(config, pipe)
            logger.info(f"  Loaded {name} pipeline ({len(pipe['df'])} docs)")
        else:
            logger.warning(f"  No saved model for {name}. Train first: python -m src.pipeline train_{name}")
    logger.info(f"Pipelines loaded: {list(_pipelines.keys())}")
    yield


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="NLP Sentiment & Search API",
    description="Sentiment classification and BM25 search engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
@limiter.limit(RATE_LIMIT)
async def health(request: Request, api_key: str = Depends(verify_api_key)):
    return HealthResponse(
        status="ok",
        pipelines_loaded=list(_pipelines.keys()),
    )


@app.post("/predict", response_model=PredictResponse)
@limiter.limit(RATE_LIMIT)
async def predict(request: Request, req: PredictRequest, api_key: str = Depends(verify_api_key)):
    predictor = _predictors.get(req.dataset)
    if predictor is None:
        raise HTTPException(503, f"Pipeline '{req.dataset}' not loaded. Train it first.")

    try:
        return PredictResponse(**predictor(req.text))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(500, "Prediction failed")


@app.post("/predict_batch", response_model=PredictBatchResponse)
@limiter.limit("20/minute")
async def predict_batch(request: Request, req: PredictBatchRequest, api_key: str = Depends(verify_api_key)):
    predictor = _predictors.get(req.dataset)
    if predictor is None:
        raise HTTPException(503, f"Pipeline '{req.dataset}' not loaded. Train it first.")

    results = []
    errors = 0
    for text in req.texts:
        try:
            results.append(PredictResponse(**predictor(text)))
        except HTTPException:
            errors += 1
            continue
        except Exception as e:
            logger.error(f"Batch prediction error on {text[:50]!r}: {e}")
            errors += 1
            continue

    if errors and not results:
        raise HTTPException(400, f"All {errors} texts failed preprocessing")

    if errors:
        logger.warning(f"{errors}/{len(req.texts)} texts failed in batch predict")

    return PredictBatchResponse(results=results)


@app.post("/search", response_model=SearchResponse)
@limiter.limit(RATE_LIMIT)
async def search(request: Request, req: SearchRequest, api_key: str = Depends(verify_api_key)):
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
