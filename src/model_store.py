"""Save and load trained pipelines (model, vectorizer, search index) to/from disk."""

import joblib
import json
import pandas as pd
from pathlib import Path
from typing import Optional

from src.config import AppConfig
from src.classifier import SentimentClassifier
from src.search_engine import SearchEngine
from src.vectorizers import get_vectorizer


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def save_pipeline(
    config: AppConfig,
    classifier: SentimentClassifier,
    vectorizer,
    search_df: pd.DataFrame,
    version: str = "latest",
):
    dataset = config.dataset.name
    version_dir = MODELS_DIR / dataset / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(classifier._model, version_dir / "classifier.joblib")
    joblib.dump(vectorizer, version_dir / "vectorizer.joblib")
    search_df.to_parquet(version_dir / "search_index.parquet")

    with open(version_dir / "config.json", "w") as f:
        json.dump({
            "dataset": dataset,
            "vectorizer_method": config.vectorizer.method,
            "model_type": config.model.model_type,
            "preprocessing": {
                "stemmer": config.preprocessing.stemmer,
                "tokenizer": config.preprocessing.tokenizer,
                "remove_stopwords": config.preprocessing.remove_stopwords,
            },
            "n_samples": len(search_df),
        }, f)

    print(f"  Saved pipeline to {version_dir}")


def load_pipeline(
    config: AppConfig,
    version: str = "latest",
) -> Optional[dict]:
    dataset = config.dataset.name
    version_dir = MODELS_DIR / dataset / version
    if not version_dir.exists():
        print(f"  No saved pipeline at {version_dir}")
        return None

    print(f"  Loading pipeline from {version_dir}")

    model = joblib.load(version_dir / "classifier.joblib")
    classifier = SentimentClassifier(config.model, config.mlflow)
    classifier._model = model

    vectorizer = joblib.load(version_dir / "vectorizer.joblib")
    search_df = pd.read_parquet(version_dir / "search_index.parquet")

    search_engine = SearchEngine(config.search)
    search_engine.build_index(search_df, text_column="clean_text", sentiment_column="sentiment")

    return {
        "classifier": classifier,
        "vectorizer": vectorizer,
        "search_engine": search_engine,
        "df": search_df,
    }
