"""Tokenization for downstream chunking -- word tokens (for measuring chunk
size and WER) and sentence tokens (so chunking can split on sentence
boundaries instead of blind character counts). Regex-based on purpose: no
model download, no heavy NLP dependency, good enough for chunk-sizing and
WER, which don't need linguistic tokenization."""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*|\d[\d,.]*|\S")

# Split on sentence-ending punctuation followed by whitespace and a capital
# letter/quote/digit, but not after common abbreviations -- avoids chopping
# "Mr. Draper" or "U.S." into separate "sentences".
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "messrs", "vs", "etc", "inc", "corp", "u.s"}
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def word_tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def sentence_tokenize(text: str) -> list[str]:
    """Splits a block of text into sentences, merging back any split that
    landed right after a known abbreviation."""
    raw_splits = _SENTENCE_BOUNDARY_RE.split(text)
    sentences: list[str] = []
    for part in raw_splits:
        if sentences:
            prev = sentences[-1]
            last_word = re.findall(r"[A-Za-z.]+$", prev)
            last_word = last_word[0].rstrip(".").lower() if last_word else ""
            if last_word in _ABBREVIATIONS:
                sentences[-1] = prev + " " + part
                continue
        sentences.append(part)
    return [s.strip() for s in sentences if s.strip()]


def count_tokens(text: str) -> int:
    return len(word_tokenize(text))
