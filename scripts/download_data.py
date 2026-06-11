"""Download real datasets for production use.

Usage:
    python scripts/download_data.py              # download both
    python scripts/download_data.py --amazon      # amazon only
    python scripts/download_data.py --sentiment140 # sentiment140 only
    python scripts/download_data.py --sample      # small sample for testing
"""

import argparse
import io
import os
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SENTIMENT140_URL = (
    "https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip"
)
SENTIMENT140_CSV = "training.1600000.processed.noemoticon.csv"

AMAZON_KAGGLE_DATASET = "snap/amazon-fine-food-reviews"
AMAZON_FILENAME = "Reviews.csv"


def download_sentiment140(sample: bool = False):
    dest = DATA_DIR / "sentiment140.csv"
    if dest.exists():
        print(f"  Sentiment140 already exists at {dest}, skipping.")
        return

    print(f"  Downloading Sentiment140 from {SENTIMENT140_URL}...")
    resp = urlopen(SENTIMENT140_URL)
    data = resp.read()
    zf = zipfile.ZipFile(io.BytesIO(data))

    if sample:
        print("  Reading full CSV, taking 10% sample...")
        with zf.open(SENTIMENT140_CSV) as f:
            df = pd.read_csv(
                f,
                encoding="latin-1",
                header=None,
                names=["sentiment", "id", "date", "query", "user", "text"],
            )
        df = df.sample(frac=0.1, random_state=42)
        df.to_csv(dest, index=False)
        print(f"  Saved {len(df):,} sample rows to {dest}")
    else:
        print("  Extracting full CSV...")
        zf.extract(SENTIMENT140_CSV, path=DATA_DIR)
        extracted = DATA_DIR / SENTIMENT140_CSV
        extracted.rename(dest)
        print(f"  Saved to {dest}")

    print(f"  Done. File size: {dest.stat().st_size / 1e6:.1f} MB")


def download_amazon(sample: bool = False):
    dest = DATA_DIR / "amazon_reviews.csv"
    if dest.exists():
        print(f"  Amazon reviews already exist at {dest}, skipping.")
        return

    try:
        import kagglehub
    except ImportError:
        print(
            "  kagglehub not installed. Install: pip install kagglehub\n"
            "  Or manually download from https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews"
        )
        print("  Attempting Hugging Face datasets fallback...")
        _download_amazon_hf(dest, sample)
        return

    print(f"  Downloading Amazon Fine Food Reviews from Kaggle...")
    path = kagglehub.dataset_download(AMAZON_KAGGLE_DATASET)
    src = Path(path) / AMAZON_FILENAME

    if sample:
        df = pd.read_csv(src)
        df = df.sample(frac=0.05, random_state=42)
        df.to_csv(dest, index=False)
        print(f"  Saved {len(df):,} sample rows to {dest}")
    else:
        df = pd.read_csv(src)
        df.to_csv(dest, index=False)
        print(f"  Saved {len(df):,} rows to {dest}")

    print(f"  Done. File size: {dest.stat().st_size / 1e6:.1f} MB")


def _download_amazon_hf(dest: Path, sample: bool):
    """Fallback: download 500K subset from Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "  datasets not installed. Install: pip install datasets\n"
            "  Or download manually from Kaggle."
        )
        sys.exit(1)

    print("  Loading from Hugging Face datasets (this may take a while)...")
    ds = load_dataset("amazon_polarity", split="train", trust_remote_code=True)
    df = ds.to_pandas()
    df.rename(columns={"content": "Text", "label": "Score"}, inplace=True)
    # Map label: 1=negative, 2=positive → match Amazon 5-star scale roughly
    df["Score"] = df["Score"].map({1: 1, 2: 5})

    if sample:
        df = df.sample(frac=0.05, random_state=42)

    df.to_csv(dest, index=False)
    print(f"  Saved {len(df):,} rows to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NLP datasets")
    parser.add_argument("--amazon", action="store_true", help="Download Amazon only")
    parser.add_argument("--sentiment140", action="store_true", help="Download Sentiment140 only")
    parser.add_argument("--sample", action="store_true", help="Download smaller sample")
    args = parser.parse_args()

    do_amazon = args.amazon or not args.sentiment140
    do_sentiment = args.sentiment140 or not args.amazon

    if do_amazon:
        print("Downloading Amazon Fine Food Reviews...")
        download_amazon(sample=args.sample)

    if do_sentiment:
        print("\nDownloading Sentiment140...")
        download_sentiment140(sample=args.sample)

    print("\nAll downloads complete.")
