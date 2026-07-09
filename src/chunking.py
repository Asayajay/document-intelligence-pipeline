"""Layout-aware chunking: groups LayoutBlocks into chunks up to a token
budget, instead of blind fixed-size character splitting. Rules that make it
layout-aware rather than naive:

- A table is never split across chunks and never merged with surrounding
  prose -- it's a unit of meaning on its own.
- A header stays attached to the paragraph(s) that follow it, so a chunk
  never loses the section title that gives it context.
- Chunks never span a page boundary combined with a column boundary change
  in a way that would interleave unrelated columns -- blocks are already in
  reading order (column by column) from the layout parser, so simply
  walking them in order and accumulating token counts preserves that order.
- A paragraph too long for one chunk on its own is split at sentence
  boundaries (via tokenization.sentence_tokenize), not mid-sentence.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.config import get_settings
from src.layout import LayoutBlock
from src.tokenization import count_tokens, sentence_tokenize


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    page_num: int
    block_types: list[str]


def _split_long_paragraph(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Splits at sentence boundaries. Each part after the first repeats the
    trailing sentences of the previous part (up to overlap_tokens) so a
    concept split across the boundary still has surrounding context in
    whichever chunk retrieval happens to pull back."""
    sentences = sentence_tokenize(text)
    if not sentences:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sent in sentences:
        sent_tokens = count_tokens(sent)
        if current and current_tokens + sent_tokens > max_tokens:
            parts.append(" ".join(current))
            # seed the next part with trailing sentences from this one
            carry: list[str] = []
            carry_tokens = 0
            for prev_sent in reversed(current):
                t = count_tokens(prev_sent)
                if carry_tokens + t > overlap_tokens:
                    break
                carry.insert(0, prev_sent)
                carry_tokens += t
            current, current_tokens = carry, carry_tokens
        current.append(sent)
        current_tokens += sent_tokens
    if current:
        parts.append(" ".join(current))
    return parts


def chunk_document(doc_id: str, pages_blocks: list[list[LayoutBlock]]) -> list[Chunk]:
    """pages_blocks: one list of LayoutBlocks per page, already in reading
    order (as produced by src.layout / src.ingestion)."""
    settings = get_settings().chunking
    max_tokens = settings.max_chunk_tokens

    chunks: list[Chunk] = []
    current_texts: list[str] = []
    current_types: list[str] = []
    current_tokens = 0
    current_page = None
    pending_header: str | None = None

    def flush() -> None:
        nonlocal current_texts, current_types, current_tokens, current_page
        if current_texts:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::chunk{len(chunks)}",
                    doc_id=doc_id,
                    text="\n\n".join(current_texts),
                    page_num=current_page if current_page is not None else 0,
                    block_types=list(current_types),
                )
            )
        current_texts, current_types, current_tokens, current_page = [], [], 0, None

    for page_blocks in pages_blocks:
        for block in page_blocks:
            if block.block_type == "table":
                flush()  # tables are always their own chunk
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::chunk{len(chunks)}",
                        doc_id=doc_id,
                        text=block.text,
                        page_num=block.page_num,
                        block_types=["table"],
                    )
                )
                continue

            if block.block_type == "header":
                pending_header = block.text
                continue

            text = block.text
            if pending_header:
                text = f"{pending_header}\n{text}"
                pending_header = None

            piece_tokens = count_tokens(text)
            if piece_tokens > max_tokens:
                for piece in _split_long_paragraph(text, max_tokens, settings.chunk_overlap_tokens):
                    flush()
                    current_texts = [piece]
                    current_types = [block.block_type]
                    current_tokens = count_tokens(piece)
                    current_page = block.page_num
                    flush()
                continue

            if current_tokens + piece_tokens > max_tokens:
                flush()

            current_texts.append(text)
            current_types.append(block.block_type)
            current_tokens += piece_tokens
            current_page = block.page_num

    flush()
    return [c for c in chunks if c.text.strip()]
