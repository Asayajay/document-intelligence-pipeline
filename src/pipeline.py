"""Top-level orchestration: ingest+chunk+embed+index a document, and answer
a query against whatever's indexed. This is the module scripts/ and eval/
call into rather than wiring the individual pieces themselves."""
from __future__ import annotations

from dataclasses import dataclass

from src.chunking import chunk_document
from src.config import get_settings
from src.generation import GenerationResult, build_generator
from src.ingestion import ingest_pdf
from src.retrieval import Retriever
from src.vectorstore import RetrievedChunk, VectorStore


def index_document(store: VectorStore, doc_path: str, doc_id: str, *, preprocessing_enabled: bool = True) -> int:
    """Ingests a PDF and adds its chunks to the vector store. Returns the
    number of chunks added."""
    pages = ingest_pdf(doc_path, preprocessing_enabled=preprocessing_enabled)
    blocks_by_page = [p.blocks for p in pages]
    chunks = chunk_document(doc_id, blocks_by_page)
    store.add_chunks(chunks)
    return len(chunks)


@dataclass
class QueryResult:
    query: str
    retrieved: list[RetrievedChunk]
    generation: GenerationResult


def answer_query(
    store: VectorStore,
    query: str,
    *,
    mock_mode: bool = False,
    model: str | None = None,
    api_key: str | None = None,
    top_k: int | None = None,
) -> QueryResult:
    settings = get_settings()
    retriever = Retriever(store)
    retrieved = retriever.retrieve(query, top_k=top_k)
    generator = build_generator(
        mock_mode=mock_mode,
        model=model or settings.generation.model,
        max_tokens=settings.generation.max_tokens,
        api_key=api_key,
    )
    result = generator.generate(query, retrieved)
    return QueryResult(query=query, retrieved=retrieved, generation=result)
