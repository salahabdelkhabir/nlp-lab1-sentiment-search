"""Comprehensive analysis: tuning, search eval, embeddings, stats.

Usage: python -m src.analysis
"""

import os, time, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import AMAZON_CONFIG, VectorizerConfig
from src.vectorizers import get_vectorizer, TfidfVectorizer_
from src.search_engine import SearchEngine
from src.config import SearchConfig
from src.train import load_processed
from src.preprocessing import TextPreprocessor, PreprocessingConfig

OUTPUT = "results"


def statistical_significance():
    print("\n=== STATISTICAL SIGNIFICANCE ===")
    df = load_processed(AMAZON_CONFIG)
    texts = df["clean_text"].tolist()
    y = df["sentiment"].values

    np.random.seed(42)
    if len(texts) > 50_000:
        idx = np.random.choice(len(texts), 50_000, replace=False)
        texts = [texts[i] for i in idx]
        y = y[idx]

    vc_bow = VectorizerConfig(method="bow", max_features=10_000, ngram_range=(1, 2))
    vc_tfidf = VectorizerConfig(method="tfidf", max_features=10_000, ngram_range=(1, 2))

    X_bow = get_vectorizer(vc_bow).fit_transform(texts)
    X_tfidf = get_vectorizer(vc_tfidf).fit_transform(texts)

    Xb_tr, Xb_te, y_tr, y_te = train_test_split(
        X_bow, y, test_size=0.2, random_state=42, stratify=y)
    Xt_tr, Xt_te, _, _ = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y)

    mb = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                            class_weight="balanced", random_state=42).fit(Xb_tr, y_tr)
    mt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                            class_weight="balanced", random_state=42).fit(Xt_tr, y_tr)

    yb = mb.predict(Xb_te); yt = mt.predict(Xt_te)
    ab = accuracy_score(y_te, yb); at = accuracy_score(y_te, yt)
    nb = int(ab * len(y_te)); nt = int(at * len(y_te))
    p = stats.binomtest(nt, len(y_te), ab, alternative="greater").pvalue

    print(f"  BoW accuracy:    {ab:.4f} ({nb}/{len(y_te)})")
    print(f"  TF-IDF accuracy: {at:.4f} ({nt}/{len(y_te)})")
    print(f"  Difference: {at - ab:+.4f}")
    print(f"  p-value: {p:.6f}  Significant: {'YES' if p < 0.05 else 'NO'}")

    r = {"bow_accuracy": round(ab,4), "tfidf_accuracy": round(at,4),
         "difference": round(at-ab,4), "p_value": round(p,6),
         "significant": bool(p < 0.05)}
    with open(f"{OUTPUT}/significance.json","w") as f: json.dump(r, f, indent=2)
    return r


def hyperparameter_tuning():
    print("\n=== HYPERPARAMETER TUNING ===")
    df = load_processed(AMAZON_CONFIG)
    texts = df["clean_text"].tolist(); y = df["sentiment"].values
    np.random.seed(42)
    if len(texts) > 50_000:
        idx = np.random.choice(len(texts), 50_000, replace=False)
        texts = [texts[i] for i in idx]; y = y[idx]

    vc = VectorizerConfig(method="tfidf", max_features=10_000, ngram_range=(1, 2))
    X = TfidfVectorizer_(vc).fit_transform(texts)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    results = []
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        t0 = time.time()
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=1000,
                               class_weight="balanced", random_state=42).fit(X_tr, y_tr)
        t = time.time() - t0
        yp = m.predict(X_te)
        results.append({"C": C, "Train_Time_s": round(t,2),
                        "Accuracy": round(accuracy_score(y_te, yp),4),
                        "F1": round(f1_score(y_te, yp, average="weighted"),4)})
        print(f"  C={C:6.2f}  Acc={results[-1]['Accuracy']:.4f}  F1={results[-1]['F1']:.4f}")

    pd.DataFrame(results).to_csv(f"{OUTPUT}/hyperparameter_tuning.csv", index=False)
    return results


def search_evaluation():
    print("\n=== SEARCH ENGINE EVALUATION ===")
    df = load_processed(AMAZON_CONFIG)
    if len(df) > 10_000:
        df = df.sample(10_000, random_state=42).reset_index(drop=True)

    engine = SearchEngine(SearchConfig(top_k=10))
    engine.build_index(df, text_column="clean_text", sentiment_column="sentiment")

    queries = [("great coffee maker","positive"),("terrible quality broke","negative"),
               ("average product okay","neutral"),("amazing fast delivery","positive"),
               ("worst purchase ever","negative")]

    prec = {"none":[],"positive":[],"negative":[],"neutral":[]}
    rec = {"none":[],"positive":[],"negative":[],"neutral":[]}
    ranks = []

    for q, es in queries:
        for sf in [None,"positive","negative","neutral"]:
            k = sf if sf else "none"
            r = engine.search(q, top_k=10, sentiment_filter=sf)
            if not r:
                prec[k].append(0.0); rec[k].append(0.0); continue
            rel = [x for x in r if x["sentiment"] == es]
            prec[k].append(len([x for x in rel[:5]]) / min(5, len(r)))
            rec[k].append(len(rel) / max(1, len(df[df["sentiment"]==es])))
            fr = next((i+1 for i,x in enumerate(r) if x["sentiment"]==es), None)
            if fr: ranks.append(1.0/fr)

    mrr = np.mean(ranks) if ranks else 0
    ev = {k: {"P@5": round(np.mean(prec[k]),3), "R@10": round(np.mean(rec[k]),3)}
          for k in prec}
    ev["MRR"] = round(mrr,3)
    print(f"  MRR: {mrr:.3f}")
    for k,v in ev.items():
        if k!="MRR": print(f"  {k}: P@5={v['P@5']}, R@10={v['R@10']}")

    with open(f"{OUTPUT}/search_eval.json","w") as f: json.dump(ev, f, indent=2)
    return ev


def embedding_analysis():
    print("\n=== EMBEDDING ANALYSIS ===")
    corpus = [
        "i love this product it is amazing and wonderful",
        "this is fantastic great quality excellent",
        "very happy with my purchase perfect",
        "outstanding best thing ever bought",
        "i hate this product it is terrible and awful",
        "worst purchase ever very disappointed",
        "terrible quality broke immediately",
        "do not buy this garbage useless",
        "it is okay average nothing special",
        "decent product but could be better",
        "works fine for the price nothing great",
        "middle of the road product fine i guess",
        "the cat sat on the mat",
        "dogs and cats are great pets",
    ]
    labels = ["pos","pos","pos","pos","neg","neg","neg","neg",
              "neu","neu","neu","neu","other","other"]
    cmap = {"pos":"limegreen","neg":"tomato","neu":"gold","other":"gray"}

    prep = TextPreprocessor(PreprocessingConfig(
        lowercase=True, remove_punctuation=True, remove_stopwords=True,
        stemmer="porter", min_token_length=2))
    cleaned = [prep.process(c) for c in corpus]

    vc = VectorizerConfig(method="tfidf", max_features=100, min_df=1, max_df=1.0)
    X = TfidfVectorizer_(vc).fit_transform(cleaned).toarray()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, method, title in [
        (axes[0], PCA(n_components=2).fit_transform(X), "TF-IDF + PCA"),
        (axes[1], TSNE(n_components=2, perplexity=5, random_state=42,
                        init="random", learning_rate="auto").fit_transform(X),
         "TF-IDF + t-SNE")]:
        for label in set(labels):
            m = [l==label for l in labels]
            ax.scatter(method[m,0], method[m,1], c=cmap[label], label=label,
                       s=100, alpha=0.7, edgecolors="black", linewidth=0.5)
        for i, w in enumerate(cleaned):
            tw = w.split()[0] if w.split() else ""
            ax.annotate(tw, method[i]+0.05, fontsize=7, alpha=0.8)
        ax.set_title(title, fontsize=13); ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT}/embeddings_tsne.png", dpi=150)
    print(f"  Saved {OUTPUT}/embeddings_tsne.png")


def main():
    os.makedirs(OUTPUT, exist_ok=True)
    statistical_significance()
    hyperparameter_tuning()
    search_evaluation()
    embedding_analysis()
    print(f"\n  All results saved to {OUTPUT}/")


if __name__ == "__main__":
    main()
