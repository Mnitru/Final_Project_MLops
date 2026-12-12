import pytest

from bbc.text import TextCleaner, make_normalizer

STOP = {"the", "is", "a", "of", "and"}


def cleaner(**kw) -> TextCleaner:
    return TextCleaner(stopwords=STOP, **{"normalizer": "none", **kw})


def test_lowercase_and_non_letters_removed():
    assert cleaner()("The Market FELL 3.5% in 2005!") == "market fell in"


def test_urls_removed():
    assert cleaner()("read www.bbc.co.uk and http://x.org/a now") == "read now"


def test_stopwords_and_short_tokens_removed():
    assert cleaner()("a is of x the goal") == "goal"


def test_stopwords_kept_when_disabled():
    assert cleaner(remove_stopwords=False)("the goal") == "the goal"


def test_empty_and_missing_text():
    assert cleaner()("") == ""
    assert cleaner()(None) == ""


def test_unknown_normalizer():
    with pytest.raises(ValueError):
        make_normalizer("magic")


def test_lemma_and_stem_differ(nltk_ready):
    lemma = TextCleaner(stopwords=STOP, normalizer="lemma")
    stem = TextCleaner(stopwords=STOP, normalizer="stem")
    assert lemma("companies running") == "company running"
    assert stem("companies running") == "compani run"


def test_original_negations_are_kept(nltk_ready):
    c = TextCleaner(keep_stopwords=["not", "no"], normalizer="none")
    assert c("this is not good") == "not good"
