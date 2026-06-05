"""Download datasets for Lab 1.

Usage: python -m src.download_data

Requires Kaggle API credentials (~/.kaggle/kaggle.json).

Datasets:
- Amazon Fine Food Reviews: snap/amazon-fine-food-reviews
- Sentiment140: kazanova/sentiment140
"""
import subprocess
import sys
from pathlib import Path


def download_from_kaggle(dataset: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", dataset, "-p", str(dest), "--unzip"]
    subprocess.run(cmd, check=True)
    print(f"Downloaded {dataset} to {dest}")


if __name__ == "__main__":
    base = Path("data/raw")

    print("=" * 60)
    print("Downloading Amazon Fine Food Reviews")
    print("=" * 60)
    download_from_kaggle("snap/amazon-fine-food-reviews", base)

    print()
    print("=" * 60)
    print("Downloading Sentiment140")
    print("=" * 60)
    download_from_kaggle("kazanova/sentiment140", base)

    print()
    print("Done! Datasets saved to", base.resolve())
