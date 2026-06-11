"""
DistilBERT Sentiment Classifier
===============================
Fine-tune DistilBERT on Amazon Fine Food Reviews and compare against the
classical TF-IDF + LogisticRegression baseline from this project.

Run with:  python notebooks/03_distilbert_finetune.py
Or in VS Code with # %% cells.
"""

# %% Setup
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

warnings.filterwarnings("ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# %% Load data
# Tries local project CSV first; falls back to Hugging Face datasets (Colab-friendly)

local_path = Path("data/raw/amazon_reviews.csv")
if local_path.exists():
    print("Loading local Amazon data...")
    df = pd.read_csv(local_path)
    df = df.dropna(subset=["Text", "Score"])
    df["Score"] = df["Score"].astype(int)
    label_map = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
    df["label"] = df["Score"].map(label_map)
    is_sample_data = True
else:
    print("Loading Amazon reviews from Hugging Face datasets (50K sample)...")
    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets", "-q"])
        from datasets import load_dataset

    ds = load_dataset("amazon_polarity", split="train[:50000]", trust_remote_code=True)
    df = ds.to_pandas()
    df.rename(columns={"content": "Text", "label": "Score"}, inplace=True)
    df["Score"] = df["Score"].map({1: 1, 2: 5})
    label_map = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
    df["label"] = df["Score"].map(label_map)
    is_sample_data = False

label2id = {"negative": 0, "neutral": 1, "positive": 2}
id2label = {v: k for k, v in label2id.items()}
df["label_id"] = df["label"].map(label2id)

print(f"  {len(df)} samples")
print(f"  Class distribution: {df.label.value_counts().to_dict()}")

# %% Train / val / test split
train_texts, temp_texts, train_labels, temp_labels = train_test_split(
    df["Text"].tolist(),
    df["label_id"].tolist(),
    test_size=0.3,
    random_state=42,
    stratify=df["label_id"].tolist(),
)
val_texts, test_texts, val_labels, test_labels = train_test_split(
    temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels,
)

print(f"Train: {len(train_texts)}  Val: {len(val_texts)}  Test: {len(test_texts)}")

# %% Tokenize
model_name = "distilbert-base-uncased"
tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)


def tokenize(texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors=None)


train_encodings = tokenize(train_texts)
val_encodings = tokenize(val_texts)
test_encodings = tokenize(test_texts)


class ReviewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = ReviewsDataset(train_encodings, train_labels)
val_dataset = ReviewsDataset(val_encodings, val_labels)
test_dataset = ReviewsDataset(test_encodings, test_labels)

# %% Load model
model = DistilBertForSequenceClassification.from_pretrained(
    model_name, num_labels=3, id2label=id2label, label2id=label2id,
)
model.to(DEVICE)
print(f"Trainable parameters: {model.num_parameters():,}")

# %% Training arguments
batch_size = 32 if DEVICE == "cuda" else 16

training_args = TrainingArguments(
    output_dir="./results/distilbert",
    num_train_epochs=5,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size * 2,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir="./logs/distilbert",
    logging_steps=20,
    evaluation_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    learning_rate=2e-5,
    fp16=DEVICE == "cuda",
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
)

# %% Train
print("Starting training...")
train_result = trainer.train()
print(f"Training completed in {train_result.metrics.get('train_runtime', 0):.1f}s")

# %% Evaluate
print("Evaluating on test set...")
predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=-1)
y_true = np.array(test_labels)

accuracy = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred, average="weighted")
precision = precision_score(y_true, y_pred, average="weighted")
recall = recall_score(y_true, y_pred, average="weighted")

print(f"\nDistilBERT Test Results:")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  F1 Score:  {f1:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")

cm = confusion_matrix(y_true, y_pred)
print(f"\n{'':>12} {'Neg':>6} {'Neu':>6} {'Pos':>6} {'Recall':>8}")
for i, label in enumerate(["Neg", "Neu", "Pos"]):
    total = cm[i].sum()
    rec = cm[i][i] / total if total > 0 else 0
    print(f"{label:>12} {cm[i][0]:>6} {cm[i][1]:>6} {cm[i][2]:>6} {rec:>8.3f}")
print(f"{'Precision':>12}", end="")
for j in range(3):
    total = cm[:, j].sum()
    prec = cm[j][j] / total if total > 0 else 0
    print(f"{prec:>8.3f}", end="")
print()

print("\n" + classification_report(y_true, y_pred, target_names=["negative", "neutral", "positive"]))

# %% Compare with classical baseline
print("=" * 60)
print("CLASSICAL BASELINE: TF-IDF + LogisticRegression")
print("=" * 60)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

vectorizer = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), min_df=2)
X_train_vec = vectorizer.fit_transform(train_texts)
X_test_vec = vectorizer.transform(test_texts)

clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)
clf.fit(X_train_vec, train_labels)
y_pred_cls = clf.predict(X_test_vec)

cls_accuracy = accuracy_score(test_labels, y_pred_cls)
cls_f1 = f1_score(test_labels, y_pred_cls, average="weighted")

print(f"\n{'Metric':<20} {'TF-IDF + LogReg':>20} {'DistilBERT':>20} {'Change':>12}")
print("─" * 72)
print(f"{'Accuracy':<20} {cls_accuracy:>20.4f} {accuracy:>20.4f} {(accuracy - cls_accuracy):>+11.4f}")
print(f"{'F1 Score':<20} {cls_f1:>20.4f} {f1:>20.4f} {(f1 - cls_f1):>+11.4f}")

# %% Error analysis
print("\n" + "=" * 60)
print("ERROR ANALYSIS: Where they disagree")
print("=" * 60)

disagreements = y_pred != y_pred_cls
n_disagree = disagreements.sum()
print(f"Disagreements: {n_disagree}/{len(y_pred)} ({100 * n_disagree / len(y_pred):.1f}%)")

distilbert_wins = disagreements & (y_pred == y_true)
classical_wins = disagreements & (y_pred_cls == y_true)

print(f"DistilBERT correct, Classical wrong: {distilbert_wins.sum()}")
print(f"Classical correct, DistilBERT wrong: {classical_wins.sum()}")

print("\n--- DistilBERT wins (examples) ---")
for idx in np.where(distilbert_wins)[0][:5]:
    print(f'  Text:   "{test_texts[idx][:100]}"')
    print(f"  True:   {id2label[y_true[idx]]}")
    print(f"  TF-IDF: {id2label[y_pred_cls[idx]]}")
    print(f"  Distil: {id2label[y_pred[idx]]}")
    print()

print("--- Classical wins (examples) ---")
for idx in np.where(classical_wins)[0][:5]:
    print(f'  Text:   "{test_texts[idx][:100]}"')
    print(f"  True:   {id2label[y_true[idx]]}")
    print(f"  TF-IDF: {id2label[y_pred_cls[idx]]}")
    print(f"  Distil: {id2label[y_pred[idx]]}")
    print()

# %% Save model
output_dir = Path("models/distilbert")
output_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

results = {
    "model": "distilbert-base-uncased",
    "accuracy": round(accuracy, 4),
    "f1_score": round(f1, 4),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "classical_accuracy": round(cls_accuracy, 4),
    "classical_f1": round(cls_f1, 4),
    "num_samples": len(df),
    "device": DEVICE,
    "is_sample_data": is_sample_data,
}
(results_path := output_dir / "results.json").write_text(json.dumps(results, indent=2))
print(f"Model and results saved to {output_dir}")

# %% Summary
print("""
DISTILBERT vs CLASSICAL: SUMMARY
=================================

| Aspect               | TF-IDF + LogReg           | DistilBERT                     |
|----------------------|---------------------------|--------------------------------|
| Core mechanism       | Word counts + IDF weights | Contextual attention layers    |
| "love" vs "amazing"  | Independent features      | Similar vector representations |
| Negation "not good"  | Treats words separately   | Captures phrase-level meaning  |
| Training time        | ~1 minute (CPU)          | ~10-30 minutes (GPU)           |
| Inference latency    | ~1ms per sample           | ~10-50ms per sample            |
| Data requirement     | Works with 100+ samples   | Benefits from 1,000+ samples   |
| Interpretability     | High (feature names)      | Low (attention maps help)      |

DistilBERT typically adds +2-5% accuracy on real data, with largest gains on:
  1. Negation ("not good" vs "good")
  2. Sarcasm ("great, another delay")
  3. Domain-specific language (idioms, product jargon)
""")
