#!/usr/bin/env python
"""Evaluates the RAG pipeline against eval/qa_pairs.json:

- recall@k: did a chunk from the question's actual source document show up
  in the top-k retrieved chunks (a doc-level proxy for "did we retrieve the
  right evidence", since we don't have gold chunk-id labels)
- answer quality: cosine similarity (using the same local embedding model)
  between the generated answer and the expected answer, plus the raw
  answers printed side by side so a human can judge cases the metric alone
  would miss (this matters most for the "unanswerable" questions, where a
  good answer looks nothing like the expected text but is still correct)

In real (non-mock) mode this calls the Claude API once per question, so it
prints a cost estimate and requires confirmation before running, same as
scripts/run_batch_eval.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import get_settings
from src.cost import estimate_batch_cost_usd
from src.embedding import embed_texts
from src.limits import CapExceededError, validate_batch_size, validate_model
from src.pipeline import answer_query
from src.vectorstore import VectorStore

QA_PATH = Path(__file__).resolve().parent / "qa_pairs.json"


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline against eval/qa_pairs.json")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default=settings.generation.model, choices=settings.generation.allowed_models)
    parser.add_argument("--top-k", type=int, default=settings.retrieval.top_k)
    parser.add_argument("--persist-dir", default=settings.vectorstore.persist_dir)
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt.")
    parser.add_argument("--override-caps", action="store_true")
    args = parser.parse_args()

    qa_pairs = json.loads(QA_PATH.read_text())

    try:
        validate_model(args.model)
        validate_batch_size(len(qa_pairs), args.override_caps)
    except CapExceededError as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        sys.exit(1)

    if not args.mock:
        est = estimate_batch_cost_usd(args.model, len(qa_pairs))
        print(f"Estimated ceiling cost for {len(qa_pairs)} queries on {args.model}: ${est:.4f}")
        if not args.yes:
            reply = input("Proceed? [y/N] ").strip().lower()
            if reply not in ("y", "yes"):
                print("Aborted.")
                sys.exit(0)

    store = VectorStore(persist_dir=args.persist_dir)
    if store.count() == 0:
        print("Vector store is empty -- run scripts/ingest_documents.py first.", file=sys.stderr)
        sys.exit(1)

    recall_hits = 0
    similarities = []
    total_cost = 0.0
    per_question_results = []

    for qa in qa_pairs:
        result = answer_query(store, qa["question"], mock_mode=args.mock, model=args.model, top_k=args.top_k)
        retrieved_docs = {c.doc_id for c in result.retrieved}
        hit = qa["doc_id"] in retrieved_docs
        recall_hits += int(hit)

        expected_emb, actual_emb = embed_texts([qa["expected_answer"], result.generation.answer])
        sim = cosine_sim(expected_emb, actual_emb)
        similarities.append(sim)

        from src.cost import query_cost_usd

        cost = query_cost_usd(args.model, result.generation.usage) if not args.mock else 0.0
        total_cost += cost

        per_question_results.append(
            {
                "id": qa["id"],
                "doc_id": qa["doc_id"],
                "answer_type": qa["answer_type"],
                "question": qa["question"],
                "expected_answer": qa["expected_answer"],
                "generated_answer": result.generation.answer,
                "answerable": result.generation.answerable,
                "retrieved_docs": sorted(retrieved_docs),
                "recall_hit": hit,
                "answer_similarity": round(sim, 3),
                "cost_usd": round(cost, 6),
            }
        )

        print(f"\n[{qa['id']}] ({qa['answer_type']}) {qa['question']}")
        print(f"  expected:  {qa['expected_answer']}")
        print(f"  generated: {result.generation.answer}")
        print(f"  retrieved docs: {sorted(retrieved_docs)}  (expected doc: {qa['doc_id']}, hit={hit})")
        print(f"  answer similarity: {sim:.3f}  cost: ${cost:.6f}")

    n = len(qa_pairs)
    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(f"recall@{args.top_k}: {recall_hits}/{n} = {recall_hits / n:.2%}")
    print(f"mean answer similarity: {sum(similarities) / n:.3f}")
    print(f"total cost: ${total_cost:.6f}")

    for atype in ("extractive", "synthesis", "unanswerable"):
        subset = [r for r in per_question_results if r["answer_type"] == atype]
        if not subset:
            continue
        sub_recall = sum(r["recall_hit"] for r in subset) / len(subset)
        sub_sim = sum(r["answer_similarity"] for r in subset) / len(subset)
        print(f"  {atype:<14} n={len(subset)}  recall@{args.top_k}={sub_recall:.2%}  mean similarity={sub_sim:.3f}")

    out_path = Path(__file__).resolve().parent / "rag_eval_results.json"
    out_path.write_text(json.dumps(per_question_results, indent=2))
    print(f"\nFull per-question results written to {out_path}")


if __name__ == "__main__":
    main()
