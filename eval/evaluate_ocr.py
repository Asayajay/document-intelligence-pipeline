#!/usr/bin/env python
"""Measures real OCR accuracy (WER/CER) against the hand-transcribed ground
truth, across four conditions: image preprocessing on/off crossed with text
normalization on/off. Only covers the three scanned FOMC documents -- the
two native-PDF filings don't need OCR, so there's no OCR accuracy to
measure for them (they're covered by the RAG eval instead).

This does not assume preprocessing helps. It measures each condition
independently and prints whatever the numbers actually are.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fitz
import jiwer

from src.config import get_settings
from src.image_preprocessing import preprocess_image
from src.ingestion import pixmap_to_numpy
from src.layout import parse_ocr_layout
from src.ocr import ocr_words
from src.text_normalization import normalize_text
from src.tokenization import word_tokenize

DOCS_DIR = Path(__file__).resolve().parent / "documents"
GT_DIR = Path(__file__).resolve().parent / "ground_truth"

# Which page (0-indexed) each ground truth transcription corresponds to.
GROUND_TRUTH_PAGES = {
    "fomc_1956-08-21": 5,
    "fomc_1958-05-27": 4,
    "fomc_1940-09-27": 1,
}


def best_matching_block_text(blocks, ground_truth: str) -> str:
    """Picks the OCR'd paragraph block with the highest word-overlap against
    the ground truth, so we compare like-for-like text rather than the
    whole page (which would drown out the one paragraph we transcribed)."""
    gt_words = set(word_tokenize(ground_truth.lower()))
    best_text, best_score = "", -1.0
    for block in blocks:
        if block.block_type == "table":
            continue
        block_words = set(word_tokenize(block.text.lower()))
        if not block_words:
            continue
        overlap = len(gt_words & block_words) / len(gt_words)
        if overlap > best_score:
            best_score, best_text = overlap, block.text
    return best_text


def run_condition(doc_id: str, page_num: int, *, preprocess: bool, normalize: bool) -> tuple[str, float, float]:
    page = fitz.open(DOCS_DIR / f"{doc_id}.pdf")[page_num]
    dpi = get_settings().ocr.render_dpi
    pix = page.get_pixmap(dpi=dpi)
    image = pixmap_to_numpy(pix)
    processed = preprocess_image(image, enabled=preprocess)
    words = ocr_words(processed)
    blocks = parse_ocr_layout(words, page_num, page.rect.width)

    ground_truth = (GT_DIR / f"{doc_id}.txt").read_text().strip()
    candidate = best_matching_block_text(blocks, ground_truth)
    candidate = normalize_text(candidate, enabled=normalize)

    wer = jiwer.wer(ground_truth, candidate)
    cer = jiwer.cer(ground_truth, candidate)
    return candidate, wer, cer


def main() -> None:
    conditions = [
        ("raw (no preprocessing, no normalization)", False, False),
        ("image preprocessing only", True, False),
        ("text normalization only", False, True),
        ("both", True, True),
    ]

    results: dict[str, dict[str, tuple[float, float]]] = {}
    for doc_id, page_num in GROUND_TRUTH_PAGES.items():
        print(f"\n{'=' * 70}\n{doc_id} (page {page_num})\n{'=' * 70}")
        results[doc_id] = {}
        for label, preprocess, normalize in conditions:
            candidate, wer, cer = run_condition(doc_id, page_num, preprocess=preprocess, normalize=normalize)
            results[doc_id][label] = (wer, cer)
            print(f"\n[{label}]")
            print(f"  WER={wer:.3f}  CER={cer:.3f}")
            print(f"  OCR text: {candidate[:200]}{'...' if len(candidate) > 200 else ''}")

    print(f"\n\n{'=' * 70}\nSUMMARY (word error rate / character error rate)\n{'=' * 70}")
    header = f"{'document':<20}" + "".join(f"{label[:22]:<24}" for label, _, _ in conditions)
    print(header)
    for doc_id in results:
        row = f"{doc_id:<20}"
        for label, _, _ in conditions:
            wer, cer = results[doc_id][label]
            row += f"WER={wer:.3f} CER={cer:.3f}   "
        print(row)

    print("\nAverage across documents:")
    for label, _, _ in conditions:
        avg_wer = sum(results[d][label][0] for d in results) / len(results)
        avg_cer = sum(results[d][label][1] for d in results) / len(results)
        print(f"  {label:<45} avg WER={avg_wer:.3f}  avg CER={avg_cer:.3f}")


if __name__ == "__main__":
    main()
