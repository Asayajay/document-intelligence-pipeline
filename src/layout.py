"""Layout parsing: turn a page into a list of structured blocks (header,
paragraph, table) in reading order, instead of one flattened text blob.

Native PDFs (text layer present) use PyMuPDF's block/span geometry to find
headers by relative font size and pdfplumber to pull out real tables.
Scanned pages (after OCR) use Tesseract's block/paragraph/line grouping and
word heights for the same header heuristic. Both paths funnel into the same
LayoutBlock shape so chunking doesn't need to know which path produced it.

Multi-column detection is implemented for both paths (cluster block x0 by
the configured gap fraction, then order column-by-column instead of
top-to-bottom-across-both-columns) but none of the eval documents in this
project are actually multi-column -- FOMC minutes and both SEC filings are
single-column -- so it's covered by a synthetic unit test rather than by
the real eval set.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Literal

from src.config import get_settings
from src.ocr import OCRWord

BlockType = Literal["header", "paragraph", "table"]


@dataclass
class LayoutBlock:
    block_type: BlockType
    text: str
    page_num: int
    column_index: int = 0
    bbox: tuple[float, float, float, float] | None = None
    table_rows: list[list[str]] | None = field(default=None)


def _cluster_columns(items: list[dict], page_width: float) -> dict[int, int]:
    """items: list of dicts with an "x0" key. Returns {item_index: column_index}
    by clustering x0 values with a gap threshold, then numbering clusters
    left to right."""
    gap_fraction = get_settings().layout.column_gap_fraction
    threshold = page_width * gap_fraction

    order = sorted(range(len(items)), key=lambda i: items[i]["x0"])
    cluster_id = 0
    assignment: dict[int, int] = {}
    prev_x1 = None
    for i in order:
        x0 = items[i]["x0"]
        if prev_x1 is not None and x0 - prev_x1 > threshold:
            cluster_id += 1
        assignment[i] = cluster_id
        prev_x1 = max(prev_x1 or 0, items[i].get("x1", x0))
    return assignment


def parse_native_layout(page, page_num: int) -> list[LayoutBlock]:
    """page: a PyMuPDF page object."""
    settings = get_settings().layout
    raw = page.get_text("dict")
    text_blocks = [b for b in raw["blocks"] if b.get("type") == 0 and b.get("lines")]

    font_sizes = [
        span["size"]
        for b in text_blocks
        for line in b["lines"]
        for span in line["spans"]
        if span["text"].strip()
    ]
    median_size = statistics.median(font_sizes) if font_sizes else 10.0
    header_threshold = median_size * settings.header_font_size_ratio

    items = [{"x0": b["bbox"][0], "x1": b["bbox"][2], "y0": b["bbox"][1]} for b in text_blocks]
    columns = _cluster_columns(items, page.rect.width)

    blocks: list[LayoutBlock] = []
    for i, b in enumerate(text_blocks):
        lines_text = []
        sizes = []
        for line in b["lines"]:
            line_text = "".join(span["text"] for span in line["spans"])
            if line_text.strip():
                lines_text.append(line_text)
                sizes.extend(span["size"] for span in line["spans"] if span["text"].strip())
        text = "\n".join(lines_text).strip()
        if not text:
            continue
        avg_size = sum(sizes) / len(sizes) if sizes else median_size
        block_type: BlockType = "header" if avg_size >= header_threshold and len(text) < 200 else "paragraph"
        blocks.append(
            LayoutBlock(
                block_type=block_type,
                text=text,
                page_num=page_num,
                column_index=columns.get(i, 0),
                bbox=tuple(b["bbox"]),
            )
        )

    blocks.sort(key=lambda blk: (blk.column_index, blk.bbox[1] if blk.bbox else 0))
    return blocks


def parse_pdf_native_page(fitz_page, plumber_page, page_num: int) -> list[LayoutBlock]:
    blocks = parse_native_layout(fitz_page, page_num)
    tables = plumber_page.extract_tables()
    table_blocks = []
    for t_idx, table in enumerate(tables):
        rows = [[(cell or "").strip() for cell in row] for row in table]
        rendered = "\n".join(" | ".join(row) for row in rows)
        table_blocks.append(
            LayoutBlock(
                block_type="table",
                text=rendered,
                page_num=page_num,
                column_index=0,
                table_rows=rows,
            )
        )
    return blocks + table_blocks


def parse_ocr_layout(words: list[OCRWord], page_num: int, page_width: float) -> list[LayoutBlock]:
    """Groups Tesseract word boxes into paragraphs using its own block/par
    grouping, then classifies headers by median word height."""
    settings = get_settings().layout
    if not words:
        return []

    heights = [w.height for w in words]
    median_height = statistics.median(heights)
    header_threshold = median_height * settings.header_font_size_ratio

    groups: dict[tuple[int, int], list[OCRWord]] = {}
    for w in words:
        key = (w.block_num, w.par_num)
        groups.setdefault(key, []).append(w)

    items = []
    keys = list(groups.keys())
    for key in keys:
        ws = groups[key]
        x0 = min(w.left for w in ws)
        x1 = max(w.left + w.width for w in ws)
        items.append({"x0": x0, "x1": x1})
    columns = _cluster_columns(items, page_width)

    blocks: list[LayoutBlock] = []
    for idx, key in enumerate(keys):
        ws = sorted(groups[key], key=lambda w: (w.line_num, w.left))
        lines: dict[int, list[OCRWord]] = {}
        for w in ws:
            lines.setdefault(w.line_num, []).append(w)
        line_texts = [" ".join(w.text for w in sorted(ln, key=lambda w: w.left)) for ln in lines.values()]
        text = "\n".join(line_texts).strip()
        if not text:
            continue
        avg_height = sum(w.height for w in ws) / len(ws)
        y0 = min(w.top for w in ws)
        block_type: BlockType = "header" if avg_height >= header_threshold and len(text) < 200 else "paragraph"
        blocks.append(
            LayoutBlock(
                block_type=block_type,
                text=text,
                page_num=page_num,
                column_index=columns.get(idx, 0),
                bbox=(min(w.left for w in ws), y0, max(w.left + w.width for w in ws), max(w.top + w.height for w in ws)),
            )
        )

    blocks.sort(key=lambda blk: (blk.column_index, blk.bbox[1] if blk.bbox else 0))
    return blocks
