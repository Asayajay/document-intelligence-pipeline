from src.text_normalization import dehyphenate, fix_encoding, fix_isolated_char_confusions, normalize_text, normalize_whitespace


def test_dehyphenate_joins_line_wrapped_word():
    assert dehyphenate("this is an exam-\nple sentence") == "this is an example sentence"


def test_dehyphenate_leaves_midline_hyphens_alone():
    text = "cost-of-living adjustments"
    assert dehyphenate(text) == text


def test_fix_encoding_expands_ligatures():
    assert fix_encoding("efﬁcient") == "efficient"
    assert fix_encoding("ﬁnancial") == "financial"


def test_fix_encoding_normalizes_smart_quotes_and_dashes():
    assert fix_encoding("don’t") == "don't"
    assert fix_encoding("well–known") == "well-known"


def test_fix_isolated_char_confusions_fixes_lone_pipe():
    assert fix_isolated_char_confusions("| think so") == "I think so"


def test_fix_isolated_char_confusions_does_not_touch_word_internal_pipe():
    text = "a|b"
    assert fix_isolated_char_confusions(text) == text


def test_normalize_whitespace_joins_wrapped_lines_within_paragraph():
    text = "This is a\nline-wrapped\nparagraph."
    assert normalize_whitespace(text) == "This is a line-wrapped paragraph."


def test_normalize_whitespace_preserves_paragraph_breaks():
    text = "First paragraph line one\nline two.\n\nSecond paragraph."
    result = normalize_whitespace(text)
    assert result == "First paragraph line one line two.\n\nSecond paragraph."


def test_normalize_text_disabled_is_passthrough():
    text = "exam-\nple  with   extra spaces"
    assert normalize_text(text, enabled=False) == text


def test_normalize_text_enabled_applies_full_pipeline():
    text = "This is an exam-\nple with a lone | character."
    result = normalize_text(text, enabled=True)
    assert "exam-\n" not in result
    assert "example" in result
