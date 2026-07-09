from src.tokenization import count_tokens, sentence_tokenize, word_tokenize


def test_word_tokenize_splits_on_whitespace_and_punctuation():
    tokens = word_tokenize("The rate rose 3.5 percent, then fell.")
    assert tokens == ["The", "rate", "rose", "3.5", "percent", ",", "then", "fell", "."]


def test_word_tokenize_keeps_hyphenated_and_contracted_words_whole():
    tokens = word_tokenize("cost-of-living isn't easy")
    assert "cost-of-living" in tokens
    assert "isn't" in tokens


def test_sentence_tokenize_splits_on_terminal_punctuation():
    text = "The rate rose. Employment fell. Prices held steady."
    assert sentence_tokenize(text) == ["The rate rose.", "Employment fell.", "Prices held steady."]


def test_sentence_tokenize_does_not_split_on_abbreviations():
    text = "Mr. Draper voted no. Messrs. Harrison and Davis voted aye."
    sentences = sentence_tokenize(text)
    assert len(sentences) == 2
    assert sentences[0] == "Mr. Draper voted no."


def test_count_tokens_matches_word_tokenize_length():
    text = "This has exactly six words here."
    assert count_tokens(text) == len(word_tokenize(text))
