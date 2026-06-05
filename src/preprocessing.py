import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from typing import List, Optional, Callable

from src.config import PreprocessingConfig


nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


CONTRACTION_MAP = {
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bwon't\b": "will not",
    r"\bwouldn't\b": "would not",
    r"\bshouldn't\b": "should not",
    r"\bcouldn't\b": "could not",
    r"\bcan't\b": "cannot",
    r"\bain't\b": "am not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bhasn't\b": "has not",
    r"\bhaven't\b": "have not",
    r"\bhadn't\b": "had not",
    r"\bI'm\b": "I am",
    r"\byou're\b": "you are",
    r"\bhe's\b": "he is",
    r"\bshe's\b": "she is",
    r"\bit's\b": "it is",
    r"\bwe're\b": "we are",
    r"\bthey're\b": "they are",
    r"\bI'll\b": "I will",
    r"\byou'll\b": "you will",
    r"\bhe'll\b": "he will",
    r"\bshe'll\b": "she will",
    r"\bwe'll\b": "we will",
    r"\bthey'll\b": "they will",
    r"\bI've\b": "I have",
    r"\byou've\b": "you have",
    r"\bwe've\b": "we have",
    r"\bthey've\b": "they have",
    r"\bI'd\b": "I would",
    r"\byou'd\b": "you would",
    r"\bhe'd\b": "he would",
    r"\bshe'd\b": "she would",
    r"\bwe'd\b": "we would",
    r"\bthey'd\b": "they would",
}


class TextPreprocessor:
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self._stopwords: Optional[set] = None
        self._stemmer: Optional[Callable] = None
        self._setup()

    def _setup(self):
        if self.config.remove_stopwords:
            self._stopwords = set(
                stopwords.words(self.config.stopwords_lang)
            )
        if self.config.stemmer == "porter":
            self._stemmer = PorterStemmer().stem
        elif self.config.stemmer == "lancaster":
            self._stemmer = LancasterStemmer().stem
        elif self.config.stemmer == "snowball":
            self._stemmer = SnowballStemmer("english").stem
        elif self.config.stemmer == "lemmatizer":
            self._stemmer = WordNetLemmatizer().lemmatize
        else:
            self._stemmer = lambda x: x

    def expand_contractions(self, text: str) -> str:
        for pattern, replacement in CONTRACTION_MAP.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def strip_handles(self, text: str) -> str:
        return re.sub(r"@\w+", "", text)

    def strip_urls(self, text: str) -> str:
        return re.sub(r"https?://\S+|www\.\S+", "", text)

    def normalize(self, text: str, strip_handles=False, strip_urls=False, expand_contractions=False) -> str:
        if strip_handles:
            text = self.strip_handles(text)
        if strip_urls:
            text = self.strip_urls(text)
        if expand_contractions:
            text = self.expand_contractions(text)
        if self.config.lowercase:
            text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        if self.config.tokenizer == "simple":
            tokens = text.split()
        else:
            tokens = word_tokenize(text)
        cleaned = []
        for token in tokens:
            if self.config.remove_punctuation and re.match(r"^[^\w]+$", token):
                continue
            if self.config.remove_numbers and token.isdigit():
                continue
            if len(token) < self.config.min_token_length:
                continue
            if len(token) > self.config.max_token_length:
                continue
            if self._stopwords and token.lower() in self._stopwords:
                continue
            cleaned.append(token)
        return cleaned

    def stem(self, tokens: List[str]) -> List[str]:
        return [self._stemmer(t) for t in tokens] if self._stemmer else tokens

    def process(self, text: str, strip_handles=False, strip_urls=False, expand_contractions=False) -> str:
        text = self.normalize(text, strip_handles, strip_urls, expand_contractions)
        tokens = self.tokenize(text)
        tokens = self.stem(tokens)
        return " ".join(tokens)

    def process_dataset(self, df: pd.DataFrame, text_column: str, strip_handles=False, strip_urls=False, expand_contractions=False) -> pd.Series:
        import math
        texts = df[text_column].astype(str)
        batch_size = max(1, len(texts) // 10)
        results = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts.iloc[i : i + batch_size]
            results.extend(batch.apply(lambda x: self.process(x, strip_handles, strip_urls, expand_contractions)))
            pct = min(100, int((i + batch_size) / total * 100))
            print(f"  Preprocessing: {pct}% ({min(i+batch_size, total)}/{total})", end="\r")
        print(f"  Preprocessing: 100% ({total}/{total})")
        return pd.Series(results, index=df.index)
