```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#e8f4f8', 'lineColor': '#333'}}}%%
graph TB
    subgraph DATA["📦 Data Layer"]
        direction TB
        RAW[Raw CSVs<br/>Amazon 568K / Sentiment140 1.6M] --> DVC[DVC Versioning<br/>dvc.yaml / dvc.lock]
        GEN[Sample Data Generator<br/>src/generate_sample_data.py] --> RAW
        DOWNLOAD[Download Script<br/>scripts/download_data.py] --> RAW
    end

    subgraph PREPROC["⚙️ Preprocessing"]
        direction TB
        RAW --> PRE[TextPreprocessor<br/>src/preprocessing.py]
        PRE --> NORM[Normalize<br/>lowercase, punct, numbers]
        NORM --> TOKEN[Tokenize<br/>simple / nltk]
        TOKEN --> STEM[Stem / Lemmatize<br/>Porter / Lancaster / Snowball / WordNet]
        STEM --> STOP[Stopword Removal]
        STOP --> CLEAN[Cleaned Parquet<br/>data/processed/]
    end

    subgraph FEATURES["📐 Feature Extraction"]
        direction TB
        CLEAN --> VEC[Vectorizer Factory<br/>src/vectorizers.py]
        VEC --> BOW[BoW<br/>CountVectorizer]
        VEC --> TFIDF[TF-IDF<br/>TfidfVectorizer]
        VEC --> BM25[BM25<br/>rank-bm25]
        VEC --> EMB[Word Embeddings<br/>GloVe / Word2Vec]
    end

    subgraph TRAIN["🧠 Training"]
        direction TB
        TFIDF --> CLASSIFIER[SentimentClassifier<br/>LogisticRegression<br/>src/classifier.py]
        CLASSIFIER --> MLFLOW[MLflow Tracking<br/>params / metrics / artifacts]
        CLASSIFIER --> EVAL[Evaluation<br/>Accuracy / F1 / Confusion Matrix]
        EVAL --> ANALYSIS[Analysis<br/>src/analysis.py<br/>tuning / significance / t-SNE]
        BM25 --> SEARCH[SearchEngine<br/>BM25 + Sentiment Filter<br/>src/search_engine.py]
    end

    subgraph SAVE["💾 Model Store"]
        direction TB
        CLASSIFIER --> STORE[Model Store<br/>src/model_store.py]
        SEARCH --> STORE
        STORE --> PKL[models/{dataset}/latest/<br/>classifier.joblib<br/>vectorizer.joblib<br/>search_index.parquet<br/>config.json]
    end

    subgraph API["🌐 FastAPI Service"]
        direction TB
        PKL --> FAST[FastAPI App<br/>src/api.py]
        FAST --> HEALTH[GET /health]
        FAST --> PREDICT[POST /predict<br/>Single text classification]
        FAST --> BATCH[POST /predict_batch<br/>Up to 100 texts]
        FAST --> SEARCH_API[POST /search<br/>BM25 + sentiment filter]
    end

    subgraph DEPLOY["🚀 Deployment"]
        direction TB
        FAST --> DOCKER[Docker<br/>multi-stage / non-root / healthcheck]
        DOCKER --> COMPOSE[docker-compose.yml<br/>env config / restart policy]
        FAST --> DEMO[Gradio Demo UI<br/>demo.py<br/>http://localhost:7860]
    end

    subgraph CI_QUALITY["✅ CI & Quality"]
        direction TB
        CI[GitHub Actions<br/>.github/workflows/ci.yml] --> TEST[pytest<br/>30 tests]
        CI --> SMOKE[Training Smoke Test]
        PRE_COMMIT[Pre-commit Hooks<br/>flake8 / mypy / yaml-json-toml]
        MODEL_CARD[Model Card<br/>MODEL_CARD.md<br/>bias / ethics / limitations]
    end

    style DATA fill:#f9f,stroke:#333,stroke-width:2px
    style PREPROC fill:#bbf,stroke:#333
    style FEATURES fill:#bbf,stroke:#333
    style TRAIN fill:#bfb,stroke:#333
    style SAVE fill:#fbb,stroke:#333
    style API fill:#ffd,stroke:#333,stroke-width:2px
    style DEPLOY fill:#ddd,stroke:#333
    style CI_QUALITY fill:#eef,stroke:#333
```
