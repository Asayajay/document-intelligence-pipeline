"""Tesseract OCR wrapper. Two entry points: plain text (for accuracy
measurement) and structured word-box data (for layout reconstruction)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytesseract
from pytesseract import Output

from src.config import get_settings


@dataclass
class OCRWord:
    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int
    block_num: int
    par_num: int
    line_num: int


def _tesseract_config() -> str:
    settings = get_settings().ocr
    return f"--psm {settings.psm} --oem {settings.oem}"


def ocr_text(image: np.ndarray) -> str:
    """Plain extracted text, for WER/CER measurement."""
    settings = get_settings().ocr
    return pytesseract.image_to_string(image, lang=settings.lang, config=_tesseract_config())


def ocr_words(image: np.ndarray) -> list[OCRWord]:
    """Word-level boxes with block/paragraph/line grouping, used by the
    layout parser to reconstruct paragraph and column structure."""
    settings = get_settings().ocr
    data = pytesseract.image_to_data(
        image, lang=settings.lang, config=_tesseract_config(), output_type=Output.DICT
    )
    words = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        if not text:
            continue
        words.append(
            OCRWord(
                text=text,
                conf=float(data["conf"][i]),
                left=data["left"][i],
                top=data["top"][i],
                width=data["width"][i],
                height=data["height"][i],
                block_num=data["block_num"][i],
                par_num=data["par_num"][i],
                line_num=data["line_num"][i],
            )
        )
    return words
