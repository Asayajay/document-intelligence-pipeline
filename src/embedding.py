"""Local embeddings via sentence-transformers -- no API call, so indexing
is free regardless of corpus size. Model loads once per process."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import get_settings


@lru_cache
def _model() -> SentenceTransformer:
    return SentenceTransformer(get_settings().embedding.model)


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, _model().get_sentence_embedding_dimension()))
    return _model().encode(texts, convert_to_numpy=True, show_progress_bar=False)


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]
