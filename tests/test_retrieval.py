from main import tokenize


def test_strips_common_stopwords():
    # Otherwise "What is the capital of France?" scores a false BM25 match
    # against any English policy PDF purely on "the"/"is"/"of" overlap.
    tokens = tokenize("What is the capital of France?")
    assert tokens == ["capital", "france"]


def test_keeps_meaningful_words_across_scripts():
    assert "पालनहार" in tokenize("पालनहार योजना में प्रतिमाह कितनी राशि मिलती है?")
    assert "राशि" in tokenize("पालनहार योजना में प्रतिमाह कितनी राशि मिलती है?")


def test_empty_and_punctuation_only_text():
    assert tokenize("") == []
    assert tokenize("???...") == []
