"""Preprocessing CLI (separated to avoid circular imports)."""

from src.config import AMAZON_CONFIG, SENTIMENT140_CONFIG
from src.preprocessing import TextPreprocessor
from src.train import load_dataset


def preprocess():
    for cfg in [AMAZON_CONFIG, SENTIMENT140_CONFIG]:
        print(f"[{cfg.dataset.name}] Loading raw data...")
        df = load_dataset(cfg)
        preprocessor = TextPreprocessor(cfg.preprocessing)
        df["clean_text"] = preprocessor.process_dataset(
            df,
            text_column=cfg.dataset.text_column,
            strip_handles=cfg.dataset.strip_handles,
            strip_urls=cfg.dataset.strip_urls,
            expand_contractions=cfg.dataset.expand_contractions,
        )
        df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
        cfg.dataset.processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cfg.dataset.processed_path)
        print(f"  Saved {len(df)} docs to {cfg.dataset.processed_path}")
