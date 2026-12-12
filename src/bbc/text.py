"""Text cleaning: lowercasing, URL and non-letter removal, stop words, lemmatization or stemming.

This is the cleaning of Main_ML.py and Main_DL.py, written once and driven by
conf/preprocess/default.yaml.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path

import nltk

URL_RE = re.compile(r"https?://\S+|www\.\S+")

# (download name, resource path checked by nltk.data.find)
NLTK_RESOURCES = [
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
]


def ensure_nltk(data_dir: str | Path) -> None:
    """Make NLTK look in `data_dir` first, and download the corpora there if they are missing."""
    path = str(Path(data_dir).resolve())
    if path not in nltk.data.path:
        nltk.data.path.insert(0, path)
    for package, resource in NLTK_RESOURCES:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, download_dir=path, quiet=True)


def english_stopwords(keep: Iterable[str] = ()) -> frozenset[str]:
    from nltk.corpus import stopwords

    keep = set(keep)
    return frozenset(w for w in stopwords.words("english") if w not in keep)


def make_normalizer(name: str) -> Callable[[str], str]:
    """Return the word normalizer: WordNet lemmatizer, Snowball stemmer, or identity."""
    if name == "lemma":
        from nltk.stem import WordNetLemmatizer

        return lru_cache(maxsize=None)(WordNetLemmatizer().lemmatize)
    if name == "stem":
        from nltk.stem import SnowballStemmer

        return lru_cache(maxsize=None)(SnowballStemmer("english").stem)
    if name == "none":
        return lambda word: word
    raise ValueError(f"Unknown normalizer '{name}' (expected lemma, stem or none)")


class TextCleaner:
    """Turn a raw article into a string of normalized tokens separated by spaces."""

    def __init__(
        self,
        *,
        lowercase: bool = True,
        remove_urls: bool = True,
        non_letters_regex: str = "[^a-z]+",
        remove_stopwords: bool = True,
        keep_stopwords: Iterable[str] = (),
        min_token_len: int = 2,
        normalizer: str = "lemma",
        stopwords: Iterable[str] | None = None,
    ) -> None:
        self.lowercase = lowercase
        self.remove_urls = remove_urls
        self.non_letters = re.compile(non_letters_regex)
        self.min_token_len = min_token_len
        if remove_stopwords:
            self.stopwords = (
                frozenset(stopwords) if stopwords is not None else english_stopwords(keep_stopwords)
            )
        else:
            self.stopwords = frozenset()
        self.normalize = make_normalizer(normalizer)

    @classmethod
    def from_config(cls, cfg, stopwords: Iterable[str] | None = None) -> TextCleaner:
        return cls(
            lowercase=cfg.lowercase,
            remove_urls=cfg.remove_urls,
            non_letters_regex=cfg.non_letters_regex,
            remove_stopwords=cfg.remove_stopwords,
            keep_stopwords=list(cfg.keep_stopwords),
            min_token_len=cfg.min_token_len,
            normalizer=cfg.normalizer,
            stopwords=stopwords,
        )

    def tokens(self, text: str) -> list[str]:
        text = "" if text is None else str(text)
        if self.lowercase:
            text = text.lower()
        if self.remove_urls:
            text = URL_RE.sub(" ", text)
        text = self.non_letters.sub(" ", text)
        words = [
            w for w in text.split() if len(w) >= self.min_token_len and w not in self.stopwords
        ]
        return [self.normalize(w) for w in words]

    def __call__(self, text: str) -> str:
        return " ".join(self.tokens(text))
