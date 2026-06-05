import mlflow
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Optional

from src.config import AppConfig, AMAZON_CONFIG, SENTIMENT140_CONFIG
from src.preprocessing import TextPreprocessor
from src.vectorizers import get_vectorizer
from src.classifier import SentimentClassifier
from src.search_engine import SearchEngine


def load_dataset(config: AppConfig) -> pd.DataFrame:
    path = config.dataset.raw_path
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if config.dataset.name == "amazon":
        df = pd.read_csv(path)
        df = df.dropna(subset=[config.dataset.text_column, config.dataset.label_column])
        df = df[df[config.dataset.text_column].str.len() >= config.dataset.min_text_len]
        df[config.dataset.label_column] = df[config.dataset.label_column].astype(int)
        if config.dataset.label_map:
            df["sentiment"] = df[config.dataset.label_column].map(config.dataset.label_map)
    elif config.dataset.name == "sentiment140":
        df = pd.read_csv(
            path,
            encoding="latin-1",
            names=["sentiment", "id", "date", "query", "user", "text"],
        )
        df = df.dropna(subset=["text"])
        df["sentiment"] = df["sentiment"].map(config.dataset.label_map)
    else:
        raise ValueError(f"Unknown dataset: {config.dataset.name}")

    if config.dataset.sample_frac < 1.0:
        df = df.sample(frac=config.dataset.sample_frac, random_state=42)

    return df.reset_index(drop=True)


def load_processed(config: AppConfig) -> pd.DataFrame:
    path = config.dataset.processed_path
    if path.exists():
        print(f"  Loading pre-processed data from {path}")
        return pd.read_parquet(path)
    print(f"  Processed file not found, loading from raw CSV...")
    df = load_dataset(config)
    preprocessor = TextPreprocessor(config.preprocessing)
    df["clean_text"] = preprocessor.process_dataset(
        df,
        text_column=config.dataset.text_column,
        strip_handles=config.dataset.strip_handles,
        strip_urls=config.dataset.strip_urls,
        expand_contractions=config.dataset.expand_contractions,
    )
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


def run_pipeline(config: AppConfig, experiment_name: Optional[str] = None) -> dict:
    mlflow.set_tracking_uri(str(config.mlflow.tracking_uri))
    exp_name = experiment_name or config.mlflow.experiment_name
    mlflow.set_experiment(exp_name)

    print(f"[{config.dataset.name}] Loading data...")
    df = load_processed(config)

    print(f"[{config.dataset.name}] Vectorizing with {config.vectorizer.method}...")
    vectorizer = get_vectorizer(config.vectorizer)
    X = vectorizer.fit_transform(df["clean_text"].tolist())

    label_col = "sentiment"
    y = df[label_col].values

    print(f"[{config.dataset.name}] Splitting data ({X.shape[0]} samples)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.model.test_size, random_state=config.model.random_state, stratify=y
    )

    print(f"[{config.dataset.name}] Training classifier...")
    classifier = SentimentClassifier(config.model, config.mlflow)
    classifier.train(X_train, y_train, label_map=config.dataset.label_map)

    print(f"[{config.dataset.name}] Evaluating...")
    metrics = classifier.evaluate(X_test, y_test)
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1 Score: {metrics['f1_score']:.4f}")

    print(f"[{config.dataset.name}] Building search index ({len(df)} docs)...")
    search_engine = SearchEngine(config.search)
    search_engine.build_index(df, text_column="clean_text", sentiment_column="sentiment")

    return {
        "config": config,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "search_engine": search_engine,
        "metrics": metrics,
        "df": df,
    }


def train_amazon():
    return run_pipeline(AMAZON_CONFIG, experiment_name="amazon_sentiment")


def train_sentiment140():
    return run_pipeline(SENTIMENT140_CONFIG, experiment_name="sentiment140_sentiment")


if __name__ == "__main__":
    train_amazon()
