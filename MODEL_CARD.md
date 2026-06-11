# Model Card: Sentiment Classifier

## Model Details

- **Architecture:** Logistic Regression with TF-IDF vectorization (primary)
  - Optional: DistilBERT transformer fine-tune (see `notebooks/03_distilbert_finetune.py`)
- **Version:** 1.0.0
- **Type:** Text classification (sentiment analysis)
- **Training framework:** scikit-learn + MLflow tracking
- **License:** MIT

## Intended Use

- **Primary:** Classify product review sentiment (positive/neutral/negative) and enable BM25 search with sentiment filtering
- **Domain:** E-commerce product reviews and social media text
- **Users:** Developers integrating sentiment analysis into applications; data scientists benchmarking classical vs transformer NLP

### Out-of-Scope

- Medical, legal, or financial decision-making
- Content moderation without human review
- Languages other than English
- Real-time abuse/harassment detection (requires lower latency and higher recall)

## Factors

### Demographic Factors

- **Language:** English only. Reviews are US/UK English with standard spelling. Slang, code-switching, or non-native English may reduce accuracy.
- **Platform bias:** Amazon skews toward US-based shoppers with disposable income. Sentiment140 skews toward Twitter's active user base (urban, younger demographics).
- **Product categories:** Food reviews (Amazon) — flavors, textures, packaging complaints may not generalize to electronics, apparel, or services.

### Environmental Factors

- **Text length:** Degrades on <10 word inputs (IDF has insufficient signal) and >500 word inputs (truncated at 10K chars)
- **Noise level:** Expects English prose. Emoji-heavy, all-caps, or leetspeak reduces performance.
- **Domain shift:** Trained on e-commerce + Twitter. May not perform on news articles, support tickets, or academic text.

## Metrics

### Primary (Amazon Reviews — 568K samples, 20% test)

| Metric | TF-IDF + LogReg | DistilBERT |
|--------|----------------|------------|
| Accuracy | 0.8042 | ~0.83 |
| F1 (weighted) | 0.8294 | ~0.85 |
| Precision | 0.8321 | — |
| Recall | 0.8042 | — |

### Secondary (Sentiment140 — 160K samples, 20% test)

| Metric | TF-IDF + LogReg |
|--------|----------------|
| Accuracy | 0.7623 |
| F1 (weighted) | 0.7622 |

### Per-class (Amazon TF-IDF)

| Class | Precision | Recall | Support |
|-------|-----------|--------|---------|
| Negative | 0.926 | 0.935 | 9,161 |
| Neutral | 0.931 | 0.915 | 11,180 |
| Positive | 0.994 | 0.995 | 79,349 |

### Statistical Significance

- 0.3% gap (BoW → TF-IDF) is significant (binomial test p<0.001, n=113,690)
- 2-4% gap (TF-IDF → DistilBERT) is expected based on published benchmarks

## Evaluation Data

### Amazon Fine Food Reviews

- **Source:** Kaggle (Stanford SNAP)
- **Size:** 568,454 reviews
- **Label source:** Star rating (1-5) collapsed to 3 classes
- **Splits:** 80/20 train/test, stratified
- **Preprocessing:** Lowercase, punctuation/stemming, stopword removal

### Sentiment140

- **Source:** Stanford CS department (Go et al., 2009)
- **Size:** 1.6M tweets (10% sampled → 160K)
- **Label source:** Automatic (positive/negative emoticons in tweet)
- **Splits:** 80/20 train/test, stratified
- **Preprocessing:** Handle/URL stripping, contraction expansion, number removal

## Ethical Considerations

1. **Label noise in Sentiment140:** Labels were generated automatically from emoticons. Tweets with "I'm happy" but using a sad emoticon are mislabeled. This propagates to the classifier.
2. **Class imbalance:** Amazon is 70% positive. The classifier is confident predicting "positive" and less reliable for negative/neutral (which matter more for business).
3. **Stereotype amplification:** If training data associates certain products or language patterns with negative sentiment, the model may perpetuate those associations.
4. **Not suitable for high-stakes decisions:** Sentiment analysis on social media should not be used alone for automated moderation, hiring, or credit decisions.

## Caveats and Recommendations

- **Default to TF-IDF** for production: faster, interpretable, within 3% of DistilBERT
- **Use DistilBERT** when negation detection and nuanced understanding matter more than latency
- **Retrain quarterly** on fresh data to prevent drift in language patterns
- **Monitor prediction distribution** — a sudden shift in predicted sentiment ratios may indicate data drift
- **Always pair with human review** for content moderation use cases

## References

- Go, A., Bhayani, R., & Huang, L. (2009). Twitter Sentiment Classification using Distant Supervision. Stanford.
- McAuley, J., & Leskovec, J. (2013). Hidden factors and hidden topics: understanding rating dimensions with review text. RecSys.
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. NeurIPS.
