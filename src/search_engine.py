import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple

from src.vectorizers import Bm25Vectorizer
from src.config import SearchConfig, VectorizerConfig


class SearchEngine:
    def __init__(self, search_config: SearchConfig, vectorizer_config: Optional[VectorizerConfig] = None):
        self.config = search_config
        self._bm25_config = vectorizer_config or VectorizerConfig(
            method="bm25",
            max_features=50_000,
        )
        self._bm25_config.bm25_k1 = search_config.bm25_k1
        self._bm25_config.bm25_b = search_config.bm25_b
        self._bm25: Optional[Bm25Vectorizer] = None
        self._documents: Optional[pd.DataFrame] = None
        self._sentiment_column: Optional[str] = None

    def build_index(self, df: pd.DataFrame, text_column: str, sentiment_column: Optional[str] = None):
        self._documents = df.reset_index(drop=True)
        self._sentiment_column = sentiment_column
        self._bm25 = Bm25Vectorizer(self._bm25_config)
        self._bm25.fit(df[text_column].tolist())

    def search(
        self,
        query: str,
        top_k: int = 10,
        sentiment_filter: Optional[str] = None,
    ) -> List[Dict]:
        if self._bm25 is None or self._documents is None:
            raise ValueError("Call build_index() before search()")

        results = self._bm25.transform(query, top_k=None)
        doc_ids, scores = zip(*results) if results else ([], [])
        filtered = []

        for doc_id, score in zip(doc_ids, scores):
            row = self._documents.iloc[doc_id].to_dict()
            row["_score"] = float(score)
            row["_doc_id"] = int(doc_id)

            if sentiment_filter and self._sentiment_column:
                doc_sentiment = str(row.get(self._sentiment_column, "")).lower()
                if doc_sentiment != sentiment_filter.lower():
                    continue

            filtered.append(row)
            if len(filtered) >= top_k:
                break

        return filtered

    @property
    def document_count(self) -> int:
        return len(self._documents) if self._documents is not None else 0
