import pytest

from src.cost import TokenUsage, estimate_batch_cost_usd, estimate_query_cost_usd, query_cost_usd


def test_query_cost_uses_configured_rates():
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = query_cost_usd("claude-haiku-4-5", usage)
    assert cost == pytest.approx(1.00 + 5.00)


def test_cache_read_is_cheaper_than_full_input():
    full = query_cost_usd("claude-haiku-4-5", TokenUsage(input_tokens=1000))
    cached = query_cost_usd("claude-haiku-4-5", TokenUsage(cache_read_tokens=1000))
    assert cached < full


def test_batch_estimate_scales_linearly_with_query_count():
    one = estimate_query_cost_usd("claude-haiku-4-5")
    ten = estimate_batch_cost_usd("claude-haiku-4-5", num_queries=10)
    assert ten == pytest.approx(one * 10)
