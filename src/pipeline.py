"""CLI entry point for DVC pipeline stages and training."""

import sys
from src.config import AMAZON_CONFIG, SENTIMENT140_CONFIG
from src.train import run_pipeline
from src.model_store import save_pipeline


def train_and_save(config, experiment_name):
    result = run_pipeline(config, experiment_name)
    save_pipeline(
        config=config,
        classifier=result["classifier"],
        vectorizer=result["vectorizer"],
        search_df=result["df"],
    )
    return result


def train_amazon():
    return train_and_save(AMAZON_CONFIG, "amazon_sentiment")


def train_sentiment140():
    return train_and_save(SENTIMENT140_CONFIG, "sentiment140_sentiment")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.pipeline [preprocess|train_amazon|train_sentiment140]")
        sys.exit(1)
    command = sys.argv[1]
    if command == "preprocess":
        from src.pipeline_cli import preprocess
        preprocess()
    elif command == "train_amazon":
        train_amazon()
    elif command == "train_sentiment140":
        train_sentiment140()
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)
