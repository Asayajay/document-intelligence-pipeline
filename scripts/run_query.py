#!/usr/bin/env python
"""Single on-demand query against the indexed documents. In real mode,
prints the estimated cost before calling the API."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.cost import estimate_query_cost_usd, query_cost_usd
from src.limits import CapExceededError, validate_model
from src.pipeline import answer_query
from src.vectorstore import VectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ask a question against the indexed documents.")
    parser.add_argument("query")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default=settings.generation.model, choices=settings.generation.allowed_models)
    parser.add_argument("--top-k", type=int, default=settings.retrieval.top_k)
    parser.add_argument("--persist-dir", default=settings.vectorstore.persist_dir)
    args = parser.parse_args()

    try:
        validate_model(args.model)
    except CapExceededError as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        sys.exit(1)

    if not args.mock:
        print(f"Estimated ceiling cost for this query on {args.model}: ${estimate_query_cost_usd(args.model):.4f}")

    store = VectorStore(persist_dir=args.persist_dir)
    if store.count() == 0:
        print("Vector store is empty -- run scripts/ingest_documents.py first.", file=sys.stderr)
        sys.exit(1)

    result = answer_query(
        store, args.query, mock_mode=args.mock, model=args.model, api_key=settings.anthropic_api_key, top_k=args.top_k
    )

    print(f"\nQuery: {args.query}\n")
    print("Retrieved chunks:")
    for c in result.retrieved:
        print(f"  [{c.chunk_id}] doc={c.doc_id} page={c.page_num + 1} score={c.score:.3f}")
        print(f"    {c.text[:150]}{'...' if len(c.text) > 150 else ''}")

    print(f"\nAnswerable: {result.generation.answerable}")
    print(f"Answer: {result.generation.answer}")
    print(f"Cited: {result.generation.cited_chunk_ids}")

    cost = 0.0 if args.mock else query_cost_usd(args.model, result.generation.usage)
    print(
        f"\nTokens: in={result.generation.usage.input_tokens} out={result.generation.usage.output_tokens} "
        f"cache_read={result.generation.usage.cache_read_tokens}  cost=${cost:.6f}"
    )


if __name__ == "__main__":
    main()
