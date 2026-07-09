from src.chunking import chunk_document
from src.layout import LayoutBlock


def _block(block_type, text, page=0):
    return LayoutBlock(block_type=block_type, text=text, page_num=page, bbox=(0, 0, 100, 20))


def test_table_is_never_merged_with_surrounding_paragraphs():
    blocks = [
        _block("paragraph", "Some intro text before the table."),
        _block("table", "col1 | col2\n1 | 2"),
        _block("paragraph", "Some text after the table."),
    ]
    chunks = chunk_document("doc1", [blocks])
    table_chunks = [c for c in chunks if "table" in c.block_types]
    assert len(table_chunks) == 1
    assert table_chunks[0].block_types == ["table"]
    assert "col1" in table_chunks[0].text


def test_header_stays_attached_to_following_paragraph():
    blocks = [
        _block("header", "Section Title"),
        _block("paragraph", "Body text under the section."),
    ]
    chunks = chunk_document("doc1", [blocks])
    assert len(chunks) == 1
    assert "Section Title" in chunks[0].text
    assert "Body text" in chunks[0].text


def test_small_blocks_are_merged_up_to_token_budget():
    blocks = [_block("paragraph", f"Short paragraph number {i}.") for i in range(5)]
    chunks = chunk_document("doc1", [blocks])
    # five short paragraphs should merge into one chunk well under the budget
    assert len(chunks) == 1
    for i in range(5):
        assert f"number {i}" in chunks[0].text


def test_long_paragraph_is_split_at_sentence_boundaries_not_midword():
    long_text = " ".join(f"This is sentence number {i} in a long paragraph." for i in range(80))
    blocks = [_block("paragraph", long_text)]
    chunks = chunk_document("doc1", [blocks])
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.strip().endswith(".")  # never cut mid-sentence


def test_chunks_carry_doc_id_and_page_num():
    blocks = [_block("paragraph", "Some text.", page=3)]
    chunks = chunk_document("my-doc", [blocks])
    assert chunks[0].doc_id == "my-doc"
    assert chunks[0].page_num == 3


def test_empty_input_produces_no_chunks():
    assert chunk_document("doc1", [[]]) == []
