"""End-to-end retrieval + generation in mock mode. Embeddings are real
(local sentence-transformers, no API cost) -- only generation is mocked."""
from src.chunking import Chunk
from src.generation import MockGenerator
from src.retrieval import Retriever
from src.vectorstore import VectorStore


def _store(tmp_path) -> VectorStore:
    return VectorStore(persist_dir=str(tmp_path / "chroma"), collection="test")


def test_retriever_returns_the_most_relevant_chunk_first(tmp_path):
    store = _store(tmp_path)
    chunks = [
        Chunk("c1", "doc1", "The Federal Reserve raised interest rates by a quarter point.", 0, ["paragraph"]),
        Chunk("c2", "doc1", "Farm production reports show crop output roughly flat this year.", 0, ["paragraph"]),
        Chunk("c3", "doc1", "Retail sales for July were up three percent over a year ago.", 0, ["paragraph"]),
    ]
    store.add_chunks(chunks)

    retriever = Retriever(store)
    results = retriever.retrieve("What did the Fed do with interest rates?", top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == "c1"


def test_retriever_respects_top_k(tmp_path):
    store = _store(tmp_path)
    chunks = [Chunk(f"c{i}", "doc1", f"Filler paragraph number {i} about the economy.", 0, ["paragraph"]) for i in range(5)]
    store.add_chunks(chunks)

    results = Retriever(store).retrieve("economy", top_k=3)
    assert len(results) == 3


def test_mock_generator_cites_top_chunk_and_costs_nothing(tmp_path):
    store = _store(tmp_path)
    store.add_chunks([Chunk("c1", "doc1", "Total revenue was $62,753 million in 2024.", 0, ["table"])])
    retrieved = Retriever(store).retrieve("What was total revenue in 2024?", top_k=1)

    result = MockGenerator().generate("What was total revenue in 2024?", retrieved)
    assert result.answerable is True
    assert result.cited_chunk_ids == ["c1"]
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0


def test_mock_generator_handles_empty_retrieval():
    result = MockGenerator().generate("Unanswerable question", [])
    assert result.answerable is False
    assert result.cited_chunk_ids == []
