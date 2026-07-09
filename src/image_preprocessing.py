"""Image preprocessing for scanned pages, applied before OCR. Each step is a
plain function over a grayscale numpy array so they can be tested and
measured individually, not just as one opaque pipeline."""
from __future__ import annotations

import cv2
import numpy as np

from src.config import get_settings


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_contrast(image: np.ndarray) -> np.ndarray:
    """CLAHE (adaptive histogram equalization) -- brings out faint text on
    unevenly lit or faded scans without blowing out already-dark regions."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def denoise(image: np.ndarray) -> np.ndarray:
    """Non-local means denoising -- removes scan speckle/noise while
    preserving character edges better than a simple Gaussian blur."""
    return cv2.fastNlMeansDenoising(image, h=10)


def binarize(image: np.ndarray) -> np.ndarray:
    """Adaptive (local) thresholding, since scan illumination is rarely even
    across the whole page -- a single global threshold tends to lose text
    near the page edges on real scans."""
    return cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def estimate_skew_angle(image: np.ndarray) -> float:
    """Estimates rotation angle (degrees) via the minimum-area bounding box
    of foreground pixels. Returns 0.0 if there isn't enough foreground to
    get a stable estimate (e.g. a nearly blank page)."""
    inverted = cv2.bitwise_not(image)
    coords = np.column_stack(np.where(inverted > 0))
    if len(coords) < 100:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    # minAreaRect can report a near-90-degree "correction" for pages that
    # aren't actually skewed; clamp to a plausible scan-skew range.
    if abs(angle) > 20:
        return 0.0
    return float(angle)


def deskew(image: np.ndarray) -> np.ndarray:
    angle = estimate_skew_angle(image)
    if abs(angle) < 0.1:
        return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_image(image: np.ndarray, *, enabled: bool = True) -> np.ndarray:
    """Full pipeline in a fixed, sensible order: grayscale -> deskew (needs
    grayscale, works better before heavy denoising distorts edges) ->
    denoise -> contrast normalize -> binarize (last, since it's the step
    that most directly feeds the OCR engine).

    With enabled=False, only grayscale conversion is applied -- this is the
    "preprocessing off" baseline used for the accuracy comparison.
    """
    gray = to_grayscale(image)
    if not enabled:
        return gray

    settings = get_settings().preprocessing
    out = gray
    if settings.deskew:
        out = deskew(out)
    if settings.denoise:
        out = denoise(out)
    if settings.contrast_normalize:
        out = normalize_contrast(out)
    if settings.binarize:
        out = binarize(out)
    return out
