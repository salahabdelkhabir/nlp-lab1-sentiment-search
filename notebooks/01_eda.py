"""
EDA Notebook (runnable as a script or in VS Code with # %% cells).

Compare Amazon Reviews vs Sentiment140 datasets.
"""

import pandas as pd
import matplotlib.pyplot as plt
from src.config import AMAZON_CONFIG, SENTIMENT140_CONFIG
from src.train import load_dataset

amazon = load_dataset(AMAZON_CONFIG)
sent140 = load_dataset(SENTIMENT140_CONFIG)

print("=== Amazon Reviews ===")
print(f"Shape: {amazon.shape}")
print(f"Columns: {list(amazon.columns)}")
print(f"Label distribution:\n{amazon['Score'].value_counts().sort_index()}")

print("\n=== Sentiment140 ===")
print(f"Shape: {sent140.shape}")
print(f"Columns: {list(sent140.columns)}")
print(f"Label distribution:\n{sent140['sentiment'].value_counts()}")

# Text length analysis
amazon["text_len"] = amazon[AMAZON_CONFIG.dataset.text_column].str.len()
sent140["text_len"] = sent140[SENTIMENT140_CONFIG.dataset.text_column].str.len()

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].hist(amazon["text_len"], bins=50, edgecolor="black")
axes[0, 0].set_title("Amazon - Text Length Distribution")
axes[0, 0].set_xlabel("Length")

axes[0, 1].hist(sent140["text_len"], bins=50, edgecolor="black")
axes[0, 1].set_title("Sentiment140 - Text Length Distribution")
axes[0, 1].set_xlabel("Length")

amazon["Score"].value_counts().sort_index().plot(kind="bar", ax=axes[1, 0])
axes[1, 0].set_title("Amazon - Label Distribution")

sent140["sentiment"].value_counts().plot(kind="bar", ax=axes[1, 1])
axes[1, 1].set_title("Sentiment140 - Label Distribution")

plt.tight_layout()
plt.savefig("notebooks/eda.png", dpi=150)
print("\nSaved EDA plot to notebooks/eda.png")
