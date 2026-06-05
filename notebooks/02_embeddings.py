"""
Word Embedding visualization (runnable as script).

Compares BoW/TF-IDF vs Word Embeddings for semantic similarity.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from src.config import VectorizerConfig
from src.vectorizers import BowVectorizer, TfidfVectorizer_, WordEmbeddingVectorizer
from src.preprocessing import TextPreprocessor, PreprocessingConfig

preproc_config = PreprocessingConfig(
    lowercase=True, remove_punctuation=True, remove_stopwords=True,
    stemmer="porter", min_token_length=2,
)
preprocessor = TextPreprocessor(preproc_config)

corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs are great pets",
    "i love my pet cat",
    "the puppy played in the park",
    "the kitten was very cute",
    "i hate mosquitoes they are annoying",
    "this product is terrible",
    "the quality is bad",
    "i am very happy with this purchase",
    "this is amazing and wonderful",
    "what a fantastic experience",
]

cleaned = [preprocessor.process(t) for t in corpus]
labels = ["cat", "dog", "pets", "cat", "dog", "cat", "negative", "negative",
          "negative", "positive", "positive", "positive"]

# BoW
bow_config = VectorizerConfig(method="bow", max_features=100, min_df=1, max_df=1.0)
bow_vec = BowVectorizer(bow_config)
X_bow = bow_vec.fit_transform(cleaned).toarray()

# TF-IDF
tfidf_config = VectorizerConfig(method="tfidf", max_features=100, min_df=1, max_df=1.0)
tfidf_vec = TfidfVectorizer_(tfidf_config)
X_tfidf = tfidf_vec.fit_transform(cleaned).toarray()

# PCA visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, X, name in zip(axes, [X_bow, X_tfidf], ["BoW", "TF-IDF"]):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    colors = {"cat": "blue", "dog": "green", "pets": "cyan",
              "positive": "lime", "negative": "red"}
    for i, (x, y) in enumerate(X_pca):
        color = colors.get(labels[i], "gray")
        ax.scatter(x, y, c=color, s=100, alpha=0.7)
        ax.text(x + 0.02, y + 0.02, labels[i], fontsize=8)
    ax.set_title(f"{name} - PCA Projection")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

plt.tight_layout()
plt.savefig("notebooks/embeddings_vs_bow.png", dpi=150)
print("Saved to notebooks/embeddings_vs_bow.png")

print("\nBow features:", bow_vec.feature_names[:20])
print("\nTF-IDF features:", tfidf_vec.feature_names[:20])
