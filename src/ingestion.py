"""Document ingestion: opens a PDF, classifies each page as native
(text layer) or scanned (image-based), and routes each page through the
matching layout-parsing path. This is the one place that decides "does this
page need OCR" -- everything downstream just consumes LayoutBlocks."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import fitz
import numpy as np
import pdfplumber

from src.config import get_settings
from src.image_preprocessing import preprocess_image
from src.layout import LayoutBlock, parse_ocr_layout, parse_pdf_native_page
from src.ocr import ocr_words

SCANNED_PAGE_IMAGE_AREA_THRESHOLD = 0.6


@dataclass
class IngestedPage:
    page_num: int
    is_scanned: bool
    blocks: list[LayoutBlock]


def pixmap_to_numpy(pix: fitz.Pixmap) -> np.ndarray:
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if pix.n == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img  # already grayscale


def is_scanned_page(page: fitz.Page) -> bool:
    """A page is treated as scanned if a single embedded image covers most
    of the page -- the signature of a rasterized scan, as opposed to a
    born-digital page with real text and (at most) small inline figures."""
    page_area = page.rect.width * page.rect.height
    if page_area == 0:
        return False
    for info in page.get_image_info():
        bbox = info["bbox"]
        area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
        if area / page_area >= SCANNED_PAGE_IMAGE_AREA_THRESHOLD:
            return True
    return False


def ingest_scanned_page(page: fitz.Page, page_num: int, *, preprocessing_enabled: bool = True) -> IngestedPage:
    dpi = get_settings().ocr.render_dpi
    pix = page.get_pixmap(dpi=dpi)
    image = pixmap_to_numpy(pix)
    processed = preprocess_image(image, enabled=preprocessing_enabled)
    words = ocr_words(processed)
    blocks = parse_ocr_layout(words, page_num, page.rect.width)
    return IngestedPage(page_num=page_num, is_scanned=True, blocks=blocks)


def ingest_pdf(path: str, *, preprocessing_enabled: bool = True) -> list[IngestedPage]:
    fitz_doc = fitz.open(path)
    plumber_doc = pdfplumber.open(path)
    pages: list[IngestedPage] = []
    try:
        for i in range(fitz_doc.page_count):
            fpage = fitz_doc[i]
            if is_scanned_page(fpage):
                pages.append(ingest_scanned_page(fpage, i, preprocessing_enabled=preprocessing_enabled))
            else:
                blocks = parse_pdf_native_page(fpage, plumber_doc.pages[i], i)
                pages.append(IngestedPage(page_num=i, is_scanned=False, blocks=blocks))
    finally:
        fitz_doc.close()
        plumber_doc.close()
    return pages
