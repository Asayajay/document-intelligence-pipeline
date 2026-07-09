"""Post-OCR text cleanup: dehyphenation, whitespace/line-break normalization,
ligature/encoding fixes, and a small curated set of common OCR character
confusions. Kept conservative on purpose -- blind character substitution
(e.g. always mapping "0" to "O") does more harm than good on real text, so
each fix here only fires in a narrow, low-risk context. Measure the actual
effect with eval/evaluate_ocr.py rather than assuming it helps."""
from __future__ import annotations

import re
import unicodedata

_LIGATURE_MAP = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "--",
}

# Common Tesseract confusions on typewriter-era scans, restricted to
# contexts where the "wrong" character can't plausibly be correct.
_ISOLATED_CHAR_FIXES = {
    "|": "I",   # a lone vertical bar is essentially always a misread capital I
}


def fix_encoding(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for bad, good in _LIGATURE_MAP.items():
        text = text.replace(bad, good)
    return text


def dehyphenate(text: str) -> str:
    """Join words split across a line-wrap hyphen, e.g. "exam-\\nple" ->
    "example". Only fires when the hyphen is immediately followed by a
    newline and a lowercase letter, so it won't touch legitimate hyphenated
    compounds that happen to fall mid-line."""
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def fix_isolated_char_confusions(text: str) -> str:
    def repl(match: re.Match) -> str:
        token = match.group(0)
        return _ISOLATED_CHAR_FIXES.get(token, token)

    return re.sub(r"(?<!\S)[|](?!\S)", repl, text)


def normalize_whitespace(text: str) -> str:
    """Collapse intra-paragraph line wraps into spaces while preserving
    blank-line paragraph breaks, and collapse runs of spaces/tabs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    paragraphs = re.split(r"\n\s*\n", text)
    joined = []
    for para in paragraphs:
        lines = [line.strip() for line in para.split("\n")]
        joined.append(" ".join(line for line in lines if line))
    return "\n\n".join(p for p in joined if p).strip()


def normalize_text(text: str, *, enabled: bool = True) -> str:
    """Full cleanup pipeline. With enabled=False, returns the text
    unmodified (used as the "normalization off" baseline for measurement)."""
    if not enabled:
        return text
    text = fix_encoding(text)
    text = dehyphenate(text)
    text = fix_isolated_char_confusions(text)
    text = normalize_whitespace(text)
    return text
