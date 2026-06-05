import pytest
from src.config import PreprocessingConfig
from src.preprocessing import TextPreprocessor


@pytest.fixture
def preprocessor():
    config = PreprocessingConfig(
        lowercase=True,
        remove_punctuation=True,
        remove_stopwords=True,
        stemmer="porter",
        min_token_length=2,
    )
    return TextPreprocessor(config)


def test_lowercase(preprocessor):
    assert preprocessor.process("HELLO WORLD") == "hello world"


def test_remove_punctuation(preprocessor):
    result = preprocessor.process("hello, world!")
    assert "," not in result
    assert "!" not in result


def test_strip_handles(preprocessor):
    result = preprocessor.normalize("hello @user", strip_handles=True)
    assert "@user" not in result


def test_strip_urls(preprocessor):
    result = preprocessor.normalize("visit https://example.com", strip_urls=True)
    assert "https://example.com" not in result


def test_expand_contractions(preprocessor):
    result = preprocessor.normalize("don't can't", expand_contractions=True)
    assert "do not" in result
    assert "cannot" in result


def test_stopwords_removed(preprocessor):
    result = preprocessor.process("the cat sat on the mat")
    assert "the" not in result.split()


def test_empty_text_returns_empty(preprocessor):
    result = preprocessor.process("")
    assert result == ""


def test_min_token_length(preprocessor):
    result = preprocessor.process("a an the cat")
    assert "cat" in result


@pytest.fixture
def simple_preprocessor():
    config = PreprocessingConfig(
        lowercase=True, remove_punctuation=True, remove_stopwords=True,
        stemmer="porter", min_token_length=2, tokenizer="simple",
    )
    return TextPreprocessor(config)


def test_simple_tokenizer(simple_preprocessor):
    result = simple_preprocessor.process("hello world")
    assert result == "hello world"
