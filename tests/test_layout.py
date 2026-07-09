"""None of the real eval documents are multi-column (FOMC minutes and both
SEC filings are single-column), so the column-detection path is exercised
here with synthetic geometry instead."""
from src.layout import _cluster_columns, parse_ocr_layout
from src.ocr import OCRWord


def test_cluster_columns_separates_far_apart_blocks():
    # two blocks on the left, one on the right, on an 800pt-wide page
    items = [{"x0": 10, "x1": 200}, {"x0": 10, "x1": 180}, {"x0": 500, "x1": 700}]
    columns = _cluster_columns(items, page_width=800)
    assert columns[0] == columns[1]
    assert columns[2] != columns[0]


def test_cluster_columns_keeps_close_blocks_in_one_column():
    items = [{"x0": 10, "x1": 200}, {"x0": 210, "x1": 400}]
    columns = _cluster_columns(items, page_width=800)
    assert columns[0] == columns[1]


def _word(text, left, top, width=40, height=12, block=0, par=0, line=0):
    return OCRWord(text=text, conf=90.0, left=left, top=top, width=width, height=height, block_num=block, par_num=par, line_num=line)


def test_parse_ocr_layout_groups_words_into_paragraph_blocks():
    words = [
        _word("Hello", 10, 10, block=0, par=0, line=0),
        _word("world", 55, 10, block=0, par=0, line=0),
        _word("Second", 10, 30, block=0, par=1, line=0),
        _word("paragraph", 65, 30, block=0, par=1, line=0),
    ]
    blocks = parse_ocr_layout(words, page_num=0, page_width=800)
    assert len(blocks) == 2
    texts = [b.text for b in blocks]
    assert "Hello world" in texts
    assert "Second paragraph" in texts


def test_parse_ocr_layout_flags_large_text_as_header():
    words = [
        _word("BIG HEADER", 10, 10, height=40, block=0, par=0, line=0),
        _word("regular body text here", 10, 60, height=12, block=1, par=0, line=0),
    ]
    blocks = parse_ocr_layout(words, page_num=0, page_width=800)
    header_blocks = [b for b in blocks if b.block_type == "header"]
    assert len(header_blocks) == 1
    assert "BIG HEADER" in header_blocks[0].text


def test_parse_ocr_layout_separates_two_columns_in_reading_order():
    left_col = [
        _word("Left", 10, 10, block=0, par=0, line=0),
        _word("Leftbottom", 10, 400, block=1, par=0, line=0),
    ]
    right_col = [
        _word("Right", 500, 10, block=2, par=0, line=0),
    ]
    blocks = parse_ocr_layout(left_col + right_col, page_num=0, page_width=800)
    # left column blocks should both come before the right column block
    column_order = [b.column_index for b in blocks]
    assert column_order == sorted(column_order)
    assert blocks[-1].text == "Right"
