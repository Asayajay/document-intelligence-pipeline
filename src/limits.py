"""Cost-control cap enforcement for batch RAG evaluation runs."""
from __future__ import annotations

from src.config import get_settings


class CapExceededError(ValueError):
    pass


def validate_batch_size(size: int, override: bool) -> None:
    hard_cap = get_settings().batch_eval.hard_cap_queries
    if size > hard_cap and not override:
        raise CapExceededError(
            f"batch size={size} exceeds the hard cap of {hard_cap} queries. "
            f"Pass --override-caps to run anyway."
        )
    if size < 1:
        raise CapExceededError("batch size must be at least 1")


def validate_model(model: str) -> None:
    allowed = get_settings().generation.allowed_models
    if model not in allowed:
        raise CapExceededError(f"model={model!r} is not in the allowed model list: {allowed}")
