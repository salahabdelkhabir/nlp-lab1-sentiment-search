from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DatasetConfig:
    name: str
    raw_path: Path
    processed_path: Path
    text_column: str
    label_column: str
    label_map: Optional[dict] = None
    strip_handles: bool = False
    strip_urls: bool = False
    expand_contractions: bool = False
    min_text_len: int = 0
    max_text_len: int = 10_000
    sample_frac: float = 1.0
    nrows: Optional[int] = None  # limit rows for faster dev iteration


@dataclass
class PreprocessingConfig:
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = False
    remove_stopwords: bool = True
    stopwords_lang: str = "english"
    stemmer: str = "porter"  # "porter", "lancaster", "snowball", "lemmatizer"
    tokenizer: str = "nltk"  # "nltk" or "simple" (simple uses str.split, much faster)
    min_token_length: int = 2
    max_token_length: int = 50


@dataclass
class VectorizerConfig:
    method: str = "tfidf"  # "bow", "tfidf", "bm25", "embedding"
    max_features: int = 10_000
    ngram_range: tuple = (1, 2)
    min_df: int = 5
    max_df: float = 0.85
    embedding_dim: int = 100
    embedding_path: Optional[Path] = None
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


@dataclass
class ModelConfig:
    model_type: str = "logistic_regression"
    C: float = 1.0
    solver: str = "lbfgs"
    max_iter: int = 1000
    class_weight: str = "balanced"
    test_size: float = 0.2
    random_state: int = 42


@dataclass
class SearchConfig:
    top_k: int = 10
    sentiment_threshold: float = 0.0
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


@dataclass
class MLflowConfig:
    tracking_uri: str = "sqlite:///" + str(PROJECT_ROOT / "mlruns" / "mlflow.db").replace("\\", "/")
    experiment_name: str = "nlp_sentiment"
    run_name: Optional[str] = None


@dataclass
class AppConfig:
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig(
        name="amazon",
        raw_path=PROJECT_ROOT / "data" / "raw" / "amazon_reviews.csv",
        processed_path=PROJECT_ROOT / "data" / "processed" / "amazon_cleaned.parquet",
        text_column="Text",
        label_column="Score",
        label_map={1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"},
    ))
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    vectorizer: VectorizerConfig = field(default_factory=VectorizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)


AMAZON_CONFIG = AppConfig(
    preprocessing=PreprocessingConfig(
        tokenizer="simple",
    ),
)

SENTIMENT140_CONFIG = AppConfig(
    dataset=DatasetConfig(
        name="sentiment140",
        raw_path=PROJECT_ROOT / "data" / "raw" / "sentiment140.csv",
        processed_path=PROJECT_ROOT / "data" / "processed" / "sentiment140_cleaned.parquet",
        text_column="text",
        label_column="sentiment",
        label_map={0: "negative", 4: "positive"},
        strip_handles=True,
        strip_urls=True,
        expand_contractions=True,
        sample_frac=0.1,
    ),
    preprocessing=PreprocessingConfig(
        remove_numbers=True,
        min_token_length=2,
        tokenizer="simple",
    ),
    vectorizer=VectorizerConfig(
        max_features=5_000,
        ngram_range=(1, 1),
    ),
)
