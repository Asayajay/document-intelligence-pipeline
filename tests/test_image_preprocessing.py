"""On the real eval documents, image preprocessing turns out to make no
measurable difference (see eval/evaluate_ocr.py) because FRASER's source
scans are already clean 1-bit bitonal images. These tests instead verify
each preprocessing step does what it claims on synthetic input built to
actually need it -- otherwise the null result on real data would be
indistinguishable from a preprocessing step that's simply broken."""
import cv2
import numpy as np

from src.image_preprocessing import binarize, denoise, deskew, estimate_skew_angle, normalize_contrast, preprocess_image, to_grayscale


def _synthetic_text_image(angle: float = 0.0, noise: bool = False) -> np.ndarray:
    img = np.full((200, 400), 255, dtype=np.uint8)
    cv2.putText(img, "TEST DOCUMENT TEXT", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    if angle:
        center = (200, 100)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, matrix, (400, 200), borderValue=255)
    if noise:
        rng = np.random.default_rng(0)
        speckle = rng.normal(0, 25, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + speckle, 0, 255).astype(np.uint8)
    return img


def test_to_grayscale_handles_color_and_gray_input():
    color = cv2.cvtColor(_synthetic_text_image(), cv2.COLOR_GRAY2BGR)
    assert to_grayscale(color).ndim == 2
    gray = _synthetic_text_image()
    assert np.array_equal(to_grayscale(gray), gray)


def test_estimate_skew_angle_detects_real_rotation():
    rotated = _synthetic_text_image(angle=8.0)
    estimated = estimate_skew_angle(rotated)
    assert 4.0 < abs(estimated) < 12.0


def test_estimate_skew_angle_near_zero_for_upright_text():
    upright = _synthetic_text_image(angle=0.0)
    assert abs(estimate_skew_angle(upright)) < 1.0


def test_deskew_reduces_measured_skew():
    rotated = _synthetic_text_image(angle=6.0)
    corrected = deskew(rotated)
    assert abs(estimate_skew_angle(corrected)) < abs(estimate_skew_angle(rotated))


def test_denoise_reduces_pixel_variance_on_noisy_image():
    noisy = _synthetic_text_image(noise=True)
    denoised = denoise(noisy)
    assert denoised.std() < noisy.std()


def test_normalize_contrast_runs_and_preserves_shape():
    img = _synthetic_text_image()
    out = normalize_contrast(img)
    assert out.shape == img.shape
    assert out.dtype == img.dtype


def test_binarize_produces_only_two_values():
    img = _synthetic_text_image(noise=True)
    out = binarize(img)
    assert set(np.unique(out).tolist()) <= {0, 255}


def test_preprocess_image_disabled_only_grayscales():
    color = cv2.cvtColor(_synthetic_text_image(angle=5.0), cv2.COLOR_GRAY2BGR)
    out = preprocess_image(color, enabled=False)
    assert out.ndim == 2
    # disabled path should NOT binarize -- more than 2 unique values expected
    assert len(np.unique(out)) > 2


def test_preprocess_image_enabled_changes_pixels_vs_disabled():
    color = cv2.cvtColor(_synthetic_text_image(angle=5.0, noise=True), cv2.COLOR_GRAY2BGR)
    off = preprocess_image(color, enabled=False)
    on = preprocess_image(color, enabled=True)
    assert not np.array_equal(off, on)
