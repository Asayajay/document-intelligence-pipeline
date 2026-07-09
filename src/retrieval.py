"""Given a query, embed it locally and pull the top-k most similar chunks
from the vector store."""
from __future__ import annotations

from src.config import get_settings
from src.embedding import embed_query
from src.vectorstore import RetrievedChunk, VectorStore


class Retriever:
    def __init__(self, store: VectorStore):
        self._store = store

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or get_settings().retrieval.top_k
        query_embedding = embed_query(query)
        return self._store.query(query_embedding, top_k=k)
