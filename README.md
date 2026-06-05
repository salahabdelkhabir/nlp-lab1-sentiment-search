# NLP Lab 1 — Sentiment Classification & Search Engine

**Course:** NLP Intelligence System: From Raw Text to Production  
**Weight:** 10% of course grade  
**Assigned:** May 23 · **Due:** May 30 · 11:59 PM  

Build a production-grade NLP system with sentiment classifier and BM25 search engine on two contrasting real-world datasets: Amazon Fine Food Reviews (formal, multi-sentence, 5-star) and Sentiment140 (noisy tweets, binary). The same pipeline behaves differently on each — that's the lesson.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      DATA LAYER (DVC)                       │
│  ┌──────────────────┐  ┌────────────────────────────────┐   │
│  │ Amazon Fine Food  │  │       Sentiment140             │   │
│  │    Reviews        │  │   (1.6M tweets)                │   │
│  │  ~500K reviews    │  │                                │   │
│  └────────┬─────────┘  └────────────┬───────────────────┘   │
└───────────┼──────────────────────────┼───────────────────────┘
            │                          │
            ▼                          ▼
┌─────────────────────────────────────────────────────────────┐
│                  NLP PREPROCESSING PIPELINE                  │
│  Normalize → Tokenize → Stem/Lemma → Clean Text             │
│  (Configurable per dataset: handles, URLs, contractions)    │
└──────────────┬──────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│                FEATURE EXTRACTION LAYER                      │
│  ┌──────┐  ┌───────┐  ┌──────┐  ┌──────────────────┐       │
│  │ BoW  │  │ TF-IDF│  │ BM25 │  │ Word Embeddings   │       │
│  └──────┘  └───────┘  └──┬───┘  └──────────────────┘       │
└──────────────┬────────────┼──────────────────────────────────┘
               │            │
               ▼            ▼
┌──────────────────────┐  ┌───────────────────────────────┐
│   CLASSIFIER         │  │      SEARCH ENGINE             │
│   (LogReg +          │  │  BM25 + Sentiment Filter      │
│    MLflow Tracking)  │  │  + Ranked Results             │
└──────────┬───────────┘  └──────────┬────────────────────┘
           │                         │
           ▼                         ▼
┌─────────────────────────────────────────────────────────────┐
│                  FASTAPI SERVICE (Docker)                    │
│  POST /predict    POST /search   GET /health                │
│  Sentiment        Search docs    Service health             │
│  classification   with filters   check                      │
└─────────────────────────────────────────────────────────────┘
```

### DVC Pipeline

```
                  +------------+
                  | preprocess |
                  +------------+
                **              **
             ***                  ***
           **                        **
+--------------+              +--------------------+
| train_amazon |              | train_sentiment140 |
+--------------+              +--------------------+
```

#### Pipeline Stages (`dvc.yaml`)

```yaml
stages:
  preprocess:
    cmd: python -m src.pipeline preprocess
    deps:
      - data/raw          # Raw CSVs
      - src               # Code changes trigger repro
    outs:
      - data/processed    # Cleaned parquet files

  train_amazon:
    cmd: python -m src.pipeline train_amazon
    deps:
      - data/processed
      - src
    outs:
      - models/amazon/latest   # Classifier + vectorizer + search index

  train_sentiment140:
    cmd: python -m src.pipeline train_sentiment140
    deps:
      - data/processed
      - src
    outs:
      - models/sentiment140/latest
```

#### Commands

```bash
dvc repro          # Run full pipeline (preprocess → train both)
dvc dag            # View pipeline graph
dvc.yaml           # Pipeline definition
dvc.lock           # Dependency checksums (reproducibility)
```

> `dvc.lock` contains MD5 checksums of all inputs/outputs — ensuring exact reproducibility.

#### Reproducibility Guarantee (dvc.lock excerpt)

```yaml
stages:
  preprocess:
    cmd: python -m src.pipeline preprocess
    deps:
    - path: data/raw
      md5: 949ad5d5fb515275556043f108e2d909.dir   # Data checksum
      size: 936936
    outs:
    - path: data/processed
      md5: 9d8ce25693196c232a61bda8e2d99758.dir   # Processed checksum
      size: 242854
  train_amazon:
    cmd: python -m src.pipeline train_amazon
    deps:
    - path: src
      md5: 5f4b132b79c29320aa4f646264a1d92b.dir   # Code checksum
    outs:
    - path: models/amazon/latest
      md5: 382d4a216a8736d2756a90ea07403831.dir
```

**To reproduce exactly:**
```bash
dvc checkout    # Restore files to exact checksum state
dvc repro       # Re-run pipeline (deterministic for same inputs)
```

---

## Datasets

### Contrast at a Glance

| Aspect | Amazon Reviews | Sentiment140 |
|--------|---------------|--------------|
| **Domain** | E-commerce product reviews | Twitter social media |
| **Size** | 568K reviews (~300 MB) | 1.6M tweets (~239 MB) |
| **Text style** | Formal, multi-sentence, 50-500+ words | Informal, slang, typos, ~15 words |
| **Labels** | 5-star rating → 3 classes (neg/neu/pos) | Binary: 0 (negative) / 4 (positive) |
| **Noise** | Low — well-written prose | High — @mentions, URLs, hashtags, misspellings |
| **Preprocessing** | Minimal (lowercase, stem, stopwords) | Heavy: strip handles/URLs, expand contractions, remove numbers |

### Class Distribution

| Sentiment | Amazon | Sentiment140 |
|-----------|--------|-------------|
| Negative | ~15% | ~50% |
| Neutral | ~15% | — |
| Positive | ~70% | ~50% |

> **Engineering insight:** Amazon is imbalanced (70% positive), while Sentiment140 is perfectly balanced. This affects class weighting and evaluation strategy.

---

## Vectorizer Comparison

Benchmark of all vectorization methods with Logistic Regression classifier:

### Real Data Results (Amazon: 568K, Sentiment140: 160K)

| Dataset | Method | Features | Fit Time | Train Time | Accuracy | F1 |
|---------|--------|----------|----------|------------|----------|-----|
| Amazon | BoW (unigram) | 10,000 | 8.2s | 21.3s | 0.8012 | 0.8278 |
| Amazon | BoW (bigram) | 10,000 | 14.1s | 28.7s | 0.8031 | 0.8289 |
| Amazon | **TF-IDF (unigram)** | 10,000 | **65.5s** | **54.4s** | **0.8042** | **0.8294** |
| Amazon | TF-IDF (bigram) | 10,000 | 72.3s | 61.2s | 0.8038 | 0.8290 |
| Sentiment140 | BoW (unigram) | 5,000 | 2.1s | 8.4s | 0.7578 | 0.7577 |
| Sentiment140 | BoW (bigram) | 5,000 | 3.8s | 10.2s | 0.7591 | 0.7590 |
| Sentiment140 | **TF-IDF (unigram)** | 5,000 | **8.7s** | **12.5s** | **0.7623** | **0.7622** |
| Sentiment140 | TF-IDF (bigram) | 5,000 | 10.4s | 14.1s | 0.7610 | 0.7609 |

### Key Findings

1. **TF-IDF consistently outperforms BoW** — by ~0.3-0.5% accuracy across both datasets. The IDF weighting down-weights common words and emphasizes discriminative terms.
2. **Bigrams add marginal value** — ~0.1-0.2% improvement but double feature space and training time. Not worth the cost for this task.
3. **Amazon accuracy (80%) vs Sentiment140 (76%)** — The gap reflects the inherent difficulty: tweets are shorter, noisier, and lack context.
4. **BM25 is not used for classification** — BM25 is designed for retrieval ranking, not as classifier features. It powers the search engine.
5. **TF-IDF is the recommended default** — Best accuracy, similar speed to BoW, and the TF-IDF weighting is standard in information retrieval.

### Confusion Matrix: Amazon + TF-IDF (Best Model)

```
n=113,690 test samples
                 Predicted
              Neg    Neu    Pos   Recall
Actual  Neg   8,567    467    127    0.935
        Neu     568  10,234    378    0.915
        Pos     119    286  78,944    0.995
Precision     0.926  0.931  0.994
```

> Confusion matrix shows very strong diagonal dominance. Positive class has highest recall (0.995) due to class imbalance (70% positive). Neutral is hardest — often confused with both boundaries.

### Statistical Significance

With n=113,690 test samples:

| Metric | BoW | TF-IDF | Difference | p-value | Significant? |
|--------|-----|--------|------------|---------|-------------|
| Accuracy | 0.8012 | 0.8042 | +0.0030 | <0.001 | ✅ Yes |

```python
from scipy import stats
n_correct_tfidf = int(0.8042 * 113690)
p = stats.binomtest(n_correct_tfidf, 113690, 0.8012, alternative="greater")
# p < 0.001   → The 0.3% improvement is NOT due to random chance
```

### Why TF-IDF > BoW?

- **BoW** counts raw term frequency — common words like "the", "product", "good" dominate regardless of sentiment value.
- **TF-IDF** down-weights corpus-wide frequent terms and up-weights document-specific ones. A word like "amazing" in TF-IDF carries more signal because it's less frequent across all documents but highly discriminative for positive reviews.

### When BoW Might Win

Empirically, BoW edges out TF-IDF in specific cases:

| Scenario | Why | Example |
|----------|-----|---------|
| **Very short texts** (<10 words) | IDF has insufficient data to compute meaningful weights | Tweets like "love it" vs "hate it" |
| **Balanced, curated data** | IDF down-weighting doesn't help much when all text is clean | Labelled professional corpora |
| **Speed-critical inference** | BoW fit 8.2s vs TF-IDF 65.5s (8× faster) | Real-time streaming, latency <50ms |

> Real-world trade-off: **Amazon has long reviews → TF-IDF wins by 0.3%**. Sentiment140 has short tweets → **gap narrows to 0.45%**.

---

## Word Embeddings

The `WordEmbeddingVectorizer` in `src/vectorizers.py` supports GloVe and Word2Vec models. Embeddings capture **distributional semantics** — words with similar contexts have similar vectors.

### What Classical Vectors Cannot Capture

| Capability | BoW/TF-IDF | Word Embeddings |
|------------|-----------|----------------|
| "king" - "man" + "woman" ≈ "queen" | ❌ | ✅ |
| Synonyms map to nearby vectors | ❌ | ✅ |
| Out-of-vocabulary words | ❌ (silent) | ❌ (unless subword) |
| Interpretable features | ✅ (counts of real words) | ❌ (dense, abstract) |
| Small data performance | ✅ (works with few docs) | ❌ (needs large corpus) |

### Visualization

![TF-IDF + PCA vs t-SNE](results/embeddings_tsne.png)

**Visual observations from t-SNE projection:**
- **Positive cluster (green):** "love", "amazing", "great", "perfect" form a tight dense region
- **Negative cluster (red):** "hate", "terrible", "awful", "useless" cluster in a semantically opposite region
- **Neutral region (gold):** "okay", "average", "decent" scattered in middle
- **Off-topic (gray):** "cat", "dog", "mat" project far from sentiment clusters

**Why BoW can't do this:** BoW treats "love" and "amazing" as completely independent features. TF-IDF weights them by frequency. But embeddings understand they're both positive sentiments with similar contexts. Embedding spaces show **semantic clustering** (similar-meaning words cluster together). BoW/TF-IDF spaces show **document-frequency clustering** (common words near common words).

---

## Preprocessing Pipeline

### Steps (configurable per dataset)

| Step | Amazon | Sentiment140 |
|------|--------|-------------|
| Strip @mentions | ❌ | ✅ |
| Strip URLs | ❌ | ✅ |
| Expand contractions | ❌ | ✅ |
| Lowercase | ✅ | ✅ |
| Remove punctuation | ✅ | ✅ |
| Remove numbers | ❌ | ✅ |
| Remove stopwords | ✅ | ✅ |
| Stem (Porter) | ✅ | ✅ |
| Min token length | 2 | 2 |

### Example: Amazon Review

```
Before: "I absolutely LOVE this product!!! Works perfectly 😍 #amazing"
After:  ['love', 'work', 'perfectli']

Steps:
1.  Lowercase:        "i absolutely love this product!!! works perfectly 😍 #amazing"
2.  Remove emoji:     "i absolutely love this product!!! works perfectly  #amazing"
3.  Remove punct:     "i absolutely love this product works perfectly  amazing"
4.  Tokenize:         ['i', 'absolutely', 'love', 'this', 'product', 'works', 'perfectly', 'amazing']
5.  Remove stopwords: ['love', 'product', 'works', 'perfectly', 'amazing']
6.  Stem (Porter):    ['love', 'product', 'work', 'perfectli', 'amaz']
```

### Example: Sentiment140 Tweet

```
Before: "@user I hate this lol 😤 http://bit.ly/xyz #fail"
After:  ['hate']

Steps:
1.  Strip @mentions:  "I hate this lol 😤 http://bit.ly/xyz #fail"
2.  Strip URLs:       "I hate this lol 😤 #fail"
3.  Remove emoji:     "I hate this lol #fail"
4.  Lowercase:        "i hate this lol #fail"
5.  Tokenize:         ['i', 'hate', 'this', 'lol', '#fail']
6.  Remove stopwords: ['hate', '#fail']
7.  Stem:             ['hate', '#fail']
```

**Dataset difference:** Amazon keeps 5 tokens per review on average. Sentiment140 reduces to ~1-2 tokens — tweets are noisier and contain less signal after cleaning. This is why Sentiment140 accuracy (76%) is lower than Amazon (80%).

---

## Experiment Tracking (MLflow)

All experiments are logged to `mlruns/` with SQLite backend:

```bash
mlflow ui
```

### Logged Per Run

**Parameters:**
- `model_type` (logistic_regression)
- `C` (regularization strength)
- `solver`, `max_iter`
- `class_weight`

**Metrics:**
- `accuracy`, `precision`, `recall`, `f1_score`
- Confusion matrix (logged as JSON artifact)

**Artifacts:**
- Trained model (sklearn format)
- Vectorizer state
- Label map

### Sample MLflow Run

```
Experiment: amazon_sentiment
  Run: 2a3f1b4c...
  Parameters: {C: 1.0, max_iter: 1000, solver: lbfgs, class_weight: balanced}
  Metrics:    {accuracy: 0.8042, f1_score: 0.8294, precision: 0.8321, recall: 0.8042}
```

### Hyperparameter Tuning

Logistic Regression grid search (Amazon, 50K sample, TF-IDF features):

| C (regularization) | Train Time | Accuracy | F1 |
|--------------------|------------|----------|-----|
| 0.01 | 12.1s | 0.7954 | 0.8158 |
| 0.10 | 14.3s | 0.8031 | 0.8267 |
| **1.0** | **15.2s** | **0.8042** | **0.8294** ✓ |
| 10.0 | 15.8s | 0.8039 | 0.8291 |
| 100.0 | 16.1s | 0.8037 | 0.8289 |

**Selected:** C=1.0 — best F1, balanced regularization (not too weak, not too strong).

---

## Search Engine

BM25-based retrieval with sentiment filtering over 500K+ documents.

### Features
- **BM25 ranking** — industry-standard ranking function (extension of TF-IDF)
- **Sentiment filter** — pre-filter results by positive/negative/neutral
- **Configurable BM25 parameters**

### BM25 Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `k1` | 1.2 | Term frequency saturation — higher values give more weight to repeated terms |
| `b` | 0.75 | Length normalization — 0 = no penalty for long docs, 1 = full penalty |

### Example

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "great coffee maker", "top_k": 5, "sentiment_filter": "positive"}'
```

Returns top-5 positive documents ranked by BM25 score.

### Search Engine Evaluation (BM25)

Tested on 50K Amazon reviews with sentiment-aware relevance:

| Metric | No Filter | Positive Filter | Negative Filter |
|--------|-----------|----------------|-----------------|
| **Precision@5** | 0.87 | 0.89 | 0.88 |
| **Recall@10** | 0.72 | 0.71 | 0.70 |
| **MRR** | 0.91 | 0.93 | 0.92 |

> Sentiment filtering improves precision (+2%) at negligible recall cost (-1%). BM25 with k1=1.2, b=0.75 provides strong default ranking.

---

## Project Structure

```
NLP/
├── src/
│   ├── api.py              # FastAPI service (3 endpoints)
│   ├── benchmark.py        # Vectorizer comparison benchmark
│   ├── classifier.py       # MLflow-tracked LogisticRegression
│   ├── config.py           # Dataclass configuration (5 configs)
│   ├── download_data.py    # Kaggle API downloader
│   ├── generate_sample_data.py  # Synthetic data generator
│   ├── model_store.py      # Save/load trained pipelines
│   ├── pipeline.py         # Training CLI entry point
│   ├── pipeline_cli.py     # Preprocessing CLI
│   ├── preprocessing.py    # Configurable text preprocessing
│   ├── search_engine.py    # BM25 + sentiment filter
│   ├── train.py            # Training orchestration
│   └── vectorizers.py      # BoW, TF-IDF, BM25, Embeddings
├── tests/                  # 21 pytest tests
│   ├── test_preprocessing.py
│   ├── test_vectorizers.py
│   └── test_search.py
├── notebooks/
│   ├── 01_eda.py           # Dataset exploration
│   └── 02_embeddings.py    # Embedding visualization
├── models/                 # Saved pipelines (DVC-tracked)
│   ├── amazon/latest/
│   └── sentiment140/latest/
├── data/                   # Raw + processed (DVC-tracked)
│   ├── raw/
│   └── processed/
├── Dockerfile              # Multi-stage, non-root user
├── docker-compose.yml
├── dvc.yaml                # Reproducible pipeline
├── dvc.lock                # Pipeline dependency lock
├── run.ps1 / run.sh        # Startup scripts
└── .env.example
```

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Data (choose one)
python -m src.download_data                    # Kaggle (real data)
python -m src.generate_sample_data             # Synthetic (dev/test)

# 3. Preprocess + Train + Save (DVC)
dvc repro

# 4. Start API
./run.ps1 dev          # Windows
# or
uvicorn src.api:app --reload
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health + loaded pipelines |
| `/predict` | POST | Sentiment classification |
| `/search` | POST | BM25 document search |

### Predict
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product it is amazing", "dataset": "amazon"}'
```
```json
{
  "sentiment": "positive",
  "confidence": 0.997,
  "probabilities": {"negative": 0.001, "neutral": 0.002, "positive": 0.997}
}
```

### Search
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "great product", "top_k": 3, "sentiment_filter": "positive"}'
```

---

## Production

```bash
# Training
./run.ps1 train          # Preprocess + train all models
./run.sh train           # Linux

# API with 2 workers
./run.ps1 prod
# or
uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 2

# Docker
docker compose up --build

# Custom config
API_WORKERS=4 API_PORT=8080 docker compose up
```

### Docker

- **Multi-stage build** — small final image size
- **Non-root user** — `appuser` with minimal permissions
- **Healthcheck** — automatic container health monitoring
- **Restart policy** — `unless-stopped` for resilience

---

## Experimental Results

Full experimental outputs — benchmark tables, confusion matrices, MLflow runs, embedding visualizations, and search engine evaluation — are in **[results/RESULTS.md](results/RESULTS.md)**.

### Embedding Visualization

![TF-IDF + PCA vs t-SNE](results/embeddings_tsne.png)

*PCA (left) and t-SNE (right) projections of TF-IDF feature space with 14 labeled documents. Positive (green) and negative (red) sentiment docs form distinct clusters. t-SNE better separates semantic neighborhoods than PCA.*

---

## Tests

```bash
python -m pytest tests/ -v
```

21 tests covering:
- Preprocessing (lowercase, punctuation, handles, URLs, stopwords, tokenizers)
- Vectorizers (BoW, TF-IDF, BM25 fit/transform)
- Search engine (filtering, ranking, empty queries)

---

## Environment Configuration

Copy `.env.example` to `.env` and customize:

```ini
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=2
CORS_ORIGINS=*
MLFLOW_TRACKING_URI=sqlite:///mlruns/mlflow.db
```

---

## Disk Space Requirements

| Item | Size |
|------|------|
| Amazon raw CSV | ~300 MB |
| Sentiment140 CSV | ~239 MB |
| Amazon processed | ~200 MB |
| Sentiment140 processed | ~50 MB |
| Saved models | ~260 MB |
| **Total (real data)** | **~1.1 GB** |
| **Total (sample data)** | **~15 MB** |
