import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from rank_bm25 import BM25Okapi
from typing import List, Optional, Union, Tuple

from src.config import VectorizerConfig


class BowVectorizer:
    def __init__(self, config: VectorizerConfig):
        self.config = config
        self._vectorizer = CountVectorizer(
            max_features=config.max_features,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
            max_df=config.max_df,
        )
        self._fitted = False

    def fit(self, texts: List[str]):
        self._vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, texts: List[str]) -> csr_matrix:
        return self._vectorizer.transform(texts)

    def fit_transform(self, texts: List[str]) -> csr_matrix:
        result = self._vectorizer.fit_transform(texts)
        self._fitted = True
        return result

    @property
    def vocabulary_size(self) -> int:
        return len(self._vectorizer.vocabulary_) if self._fitted else 0

    @property
    def feature_names(self) -> List[str]:
        return self._vectorizer.get_feature_names_out().tolist() if self._fitted else []


class TfidfVectorizer_:
    def __init__(self, config: VectorizerConfig):
        self.config = config
        self._vectorizer = TfidfVectorizer(
            max_features=config.max_features,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
            max_df=config.max_df,
        )
        self._fitted = False

    def fit(self, texts: List[str]):
        self._vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, texts: List[str]) -> csr_matrix:
        return self._vectorizer.transform(texts)

    def fit_transform(self, texts: List[str]) -> csr_matrix:
        result = self._vectorizer.fit_transform(texts)
        self._fitted = True
        return result

    @property
    def vocabulary_size(self) -> int:
        return len(self._vectorizer.vocabulary_) if self._fitted else 0

    @property
    def feature_names(self) -> List[str]:
        return self._vectorizer.get_feature_names_out().tolist() if self._fitted else []


class Bm25Vectorizer:
    def __init__(self, config: VectorizerConfig):
        self.config = config
        self._corpus: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    def fit(self, texts: List[str]):
        self._corpus = [t.split() for t in texts]
        self._bm25 = BM25Okapi(self._corpus, k1=self.config.bm25_k1, b=self.config.bm25_b)
        return self

    def transform(self, query: str, top_k: Optional[int] = None) -> List[Tuple[int, float]]:
        if self._bm25 is None:
            raise ValueError("Call fit() before transform()")
        scores = self._bm25.get_scores(query.split())
        indices = np.argsort(scores)[::-1]
        if top_k:
            indices = indices[:top_k]
        return [(int(i), float(scores[i])) for i in indices if scores[i] > 0]

    @property
    def corpus_size(self) -> int:
        return len(self._corpus)


class WordEmbeddingVectorizer:
    def __init__(self, config: VectorizerConfig):
        self.config = config
        self._embeddings: dict = {}
        self._dim = config.embedding_dim

    def load_glove(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == self._dim + 1:
                    word = parts[0]
                    vec = np.array(parts[1:], dtype=np.float32)
                    self._embeddings[word] = vec
        return self

    def _sentence_vector(self, tokens: List[str]) -> np.ndarray:
        vectors = [self._embeddings[t] for t in tokens if t in self._embeddings]
        if not vectors:
            return np.zeros(self._dim)
        return np.mean(vectors, axis=0)

    def transform(self, texts: List[str]) -> np.ndarray:
        return np.array([self._sentence_vector(t.split()) for t in texts])


def get_vectorizer(config: VectorizerConfig):
    if config.method == "bow":
        return BowVectorizer(config)
    elif config.method == "tfidf":
        return TfidfVectorizer_(config)
    elif config.method == "bm25":
        return Bm25Vectorizer(config)
    elif config.method == "embedding":
        return WordEmbeddingVectorizer(config)
    raise ValueError(f"Unknown vectorizer method: {config.method}")
