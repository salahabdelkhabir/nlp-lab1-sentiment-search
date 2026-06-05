#!/usr/bin/env bash
# Production startup script for Linux/Mac
set -euo pipefail

MODE="${1:-dev}"

case "$MODE" in
  dev)
    echo "Starting development server..."
    uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
    ;;
  prod)
    echo "Starting production server..."
    WORKERS="${API_WORKERS:-2}"
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers "$WORKERS" --loop uvloop --http httptools
    ;;
  train)
    echo "Training all models..."
    python -m src.pipeline preprocess
    python -m src.pipeline train_amazon
    python -m src.pipeline train_sentiment140
    echo "Training complete!"
    ;;
  test)
    echo "Running tests..."
    python -m pytest tests/ -v
    ;;
  *)
    echo "Usage: $0 {dev|prod|train|test}"
    exit 1
    ;;
esac
