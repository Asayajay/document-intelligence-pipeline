"""Token cost calculation for the generation step -- the only step in this
pipeline that calls the Claude API. Ingestion, OCR, chunking, embedding, and
retrieval are all local and free."""
from __future__ import annotations

from dataclasses import dataclass

from src.config import get_settings


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


def query_cost_usd(model: str, usage: TokenUsage) -> float:
    rates = get_settings().pricing_usd_per_million_tokens[model]
    input_cost = usage.input_tokens * rates.input
    cache_read_cost = usage.cache_read_tokens * rates.input * 0.1
    cache_write_cost = usage.cache_creation_tokens * rates.input * 1.25
    output_cost = usage.output_tokens * rates.output
    return (input_cost + cache_read_cost + cache_write_cost + output_cost) / 1_000_000


def estimate_query_cost_usd(model: str) -> float:
    settings = get_settings()
    rates = settings.pricing_usd_per_million_tokens[model]
    est = settings.estimate
    return (
        est.avg_input_tokens_per_query * rates.input + est.avg_output_tokens_per_query * rates.output
    ) / 1_000_000


def estimate_batch_cost_usd(model: str, num_queries: int) -> float:
    return estimate_query_cost_usd(model) * num_queries
