"""Local persistent vector store (Chroma) holding chunk embeddings plus
enough metadata (doc_id, page, chunk_id) to cite sources back to their
origin in the generation step."""
from __future__ import annotations

from dataclasses import dataclass

import chromadb

from src.chunking import Chunk
from src.config import get_settings
from src.embedding import embed_texts


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    page_num: int
    text: str
    score: float


class VectorStore:
    def __init__(self, persist_dir: str | None = None, collection: str | None = None):
        settings = get_settings().vectorstore
        self._client = chromadb.PersistentClient(path=persist_dir or settings.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection or settings.collection, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        embeddings = embed_texts([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "page_num": c.page_num, "block_types": ",".join(c.block_types)} for c in chunks],
        )

    def query(self, query_embedding, top_k: int) -> list[RetrievedChunk]:
        result = self._collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)
        out = []
        for i in range(len(result["ids"][0])):
            meta = result["metadatas"][0][i]
            # Chroma returns cosine *distance*; similarity = 1 - distance
            score = 1.0 - result["distances"][0][i]
            out.append(
                RetrievedChunk(
                    chunk_id=result["ids"][0][i],
                    doc_id=meta["doc_id"],
                    page_num=meta["page_num"],
                    text=result["documents"][0][i],
                    score=score,
                )
            )
        return out

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(self._collection.name)
        settings = get_settings().vectorstore
        self._collection = self._client.get_or_create_collection(
            name=settings.collection, metadata={"hnsw:space": "cosine"}
        )
