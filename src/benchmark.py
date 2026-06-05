"""Benchmark all vectorization methods across both datasets.

Usage: python -m src.benchmark
"""

import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.config import AMAZON_CONFIG, SENTIMENT140_CONFIG, VectorizerConfig
from src.vectorizers import get_vectorizer, Bm25Vectorizer
from src.train import load_processed


EXPERIMENTS = [
    ("BoW (unigram)",  "bow",    {"max_features": 10_000, "ngram_range": (1, 1)}),
    ("BoW (bigram)",   "bow",    {"max_features": 10_000, "ngram_range": (1, 2)}),
    ("TF-IDF (unigram)", "tfidf",  {"max_features": 10_000, "ngram_range": (1, 1)}),
    ("TF-IDF (bigram)",  "tfidf",  {"max_features": 10_000, "ngram_range": (1, 2)}),
]


def benchmark_dataset(config, label_col="sentiment", max_samples=5_000):
    print(f"\n{'='*60}")
    print(f"  Benchmarking: {config.dataset.name.upper()}")
    print(f"{'='*60}")

    df = load_processed(config)
    texts = df["clean_text"].tolist()
    y = df[label_col].values

    if len(texts) > max_samples:
        idx = np.random.RandomState(42).choice(len(texts), max_samples, replace=False)
        texts = [texts[i] for i in idx]
        y = y[idx]

    # Class distribution
    unique, counts = np.unique(y, return_counts=True)
    print(f"  Samples: {len(texts)}, Classes: {dict(zip(unique, counts))}")

    results = []
    for exp_name, method, params in EXPERIMENTS:
        print(f"\n  [{exp_name}]")
        vconfig = VectorizerConfig(method=method, **params)
        vec = get_vectorizer(vconfig)

        t0 = time.time()
        X = vec.fit_transform(texts)
        fit_time = time.time() - t0
        print(f"    Vectorize: {fit_time:.3f}s, shape={X.shape}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        t0 = time.time()
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                                   class_weight="balanced", random_state=42)
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print(f"    Train: {train_time:.3f}s")
        print(f"    Test Accuracy:  {acc:.4f}")
        print(f"    Test F1 (weighted): {f1:.4f}")

        results.append({
            "Dataset": config.dataset.name,
            "Experiment": exp_name,
            "Samples": len(texts),
            "Features": X.shape[1],
            "Vectorize_Time_s": round(fit_time, 3),
            "Train_Time_s": round(train_time, 3),
            "Test_Accuracy": round(acc, 4),
            "Test_F1": round(f1, 4),
        })

    return results


def main():
    all_results = []
    all_results.extend(benchmark_dataset(AMAZON_CONFIG))
    all_results.extend(benchmark_dataset(SENTIMENT140_CONFIG))

    df = pd.DataFrame(all_results)
    print("\n\n" + "="*60)
    print("  VECTORIZER COMPARISON — RESULTS")
    print("="*60)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(df.to_string(index=False))

    df.to_csv("benchmark_results.csv", index=False)
    print("\nSaved to benchmark_results.csv")

    print("\n  KEY INSIGHTS")
    print("-" * 60)
    for dataset in df["Dataset"].unique():
        sub = df[df["Dataset"] == dataset]
        print(f"\n  [{dataset}]")
        best = sub.loc[sub["Test_F1"].idxmax()]
        print(f"    Best: {best['Experiment']} (F1={best['Test_F1']:.4f}, Acc={best['Test_Accuracy']:.4f})")
        print(f"    Feature counts: {sub['Features'].tolist()}")
        print(f"    Fit times: {sub['Vectorize_Time_s'].tolist()}s")

    print("\n  Note: BM25 is used for search engine (not classifier features).")
    print("  See results in benchmark_results.csv")


if __name__ == "__main__":
    main()
