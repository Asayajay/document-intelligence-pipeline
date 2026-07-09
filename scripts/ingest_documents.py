#!/usr/bin/env python
"""Ingests every PDF in a directory into the vector store. Free -- OCR,
layout parsing, chunking, and embedding are all local."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.pipeline import index_document
from src.vectorstore import VectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest PDFs into the vector store.")
    parser.add_argument("--docs-dir", default="eval/documents")
    parser.add_argument("--persist-dir", default=settings.vectorstore.persist_dir)
    parser.add_argument("--reset", action="store_true", help="Clear the collection before ingesting.")
    parser.add_argument("--no-preprocessing", action="store_true", help="Disable image preprocessing on scanned pages.")
    args = parser.parse_args()

    store = VectorStore(persist_dir=args.persist_dir)
    if args.reset:
        store.reset()

    docs_dir = Path(args.docs_dir)
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {docs_dir}", file=sys.stderr)
        sys.exit(1)

    for pdf_path in pdfs:
        doc_id = pdf_path.stem
        start = time.time()
        n_chunks = index_document(
            store, str(pdf_path), doc_id, preprocessing_enabled=not args.no_preprocessing
        )
        print(f"{doc_id}: {n_chunks} chunks indexed in {time.time() - start:.1f}s")

    print(f"\nTotal chunks in store: {store.count()}")


if __name__ == "__main__":
    main()
