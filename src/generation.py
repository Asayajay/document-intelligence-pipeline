"""Generation: the only step that calls the Claude API. Retrieved chunks are
passed as numbered sources; the model must answer only from them and cite
which ones it used, or say the documents don't answer the question, rather
than falling back on its own background knowledge. Mock mode fakes this
with a templated response so the rest of the pipeline can be tested free."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.cost import TokenUsage
from src.vectorstore import RetrievedChunk

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "boolean",
            "description": "True if the provided sources contain enough information to answer the question.",
        },
        "answer": {
            "type": "string",
            "description": (
                "The answer, grounded only in the provided sources. If answerable is false, "
                "explain what's missing instead of guessing."
            ),
        },
        "cited_source_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The source numbers (e.g. 'source_1') actually used to answer.",
        },
    },
    "required": ["answerable", "answer", "cited_source_ids"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a document question-answering assistant. You will be given a user \
question and a set of numbered source excerpts retrieved from a document collection.

Rules:
- Answer only using information in the provided sources. Do not use outside knowledge, even if \
you know the answer from training.
- If the sources don't contain enough information to answer, set answerable to false and say \
what's missing -- do not guess or extrapolate.
- Cite every source you actually relied on by its id (e.g. "source_1"). Don't cite a source you \
didn't use.
- Keep the answer concise and factual: a sentence or two, with the specific numbers/facts asked \
for.

Respond only with the structured JSON object requested."""


@dataclass
class GenerationResult:
    answer: str
    answerable: bool
    cited_chunk_ids: list[str]
    usage: TokenUsage


def _format_sources(chunks: list[RetrievedChunk]) -> tuple[str, dict[str, str]]:
    lines = []
    id_map = {}
    for i, c in enumerate(chunks, start=1):
        source_id = f"source_{i}"
        id_map[source_id] = c.chunk_id
        lines.append(f"[{source_id}] (document: {c.doc_id}, page {c.page_num + 1})\n{c.text}")
    return "\n\n".join(lines), id_map


class MockGenerator:
    """Templated response, zero API cost. Picks the single highest-scoring
    chunk and echoes a snippet of it, so mock-mode runs exercise the same
    citation plumbing as real generation without calling the API."""

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer="No relevant sources were retrieved for this question.",
                answerable=False,
                cited_chunk_ids=[],
                usage=TokenUsage(),
            )
        top = chunks[0]
        snippet = top.text.strip().replace("\n", " ")[:200]
        return GenerationResult(
            answer=f"[MOCK] Based on the top retrieved source, the relevant text is: \"{snippet}...\"",
            answerable=True,
            cited_chunk_ids=[top.chunk_id],
            usage=TokenUsage(),
        )


class RealGenerator:
    def __init__(self, model: str, max_tokens: int, api_key: str | None = None):
        import anthropic

        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        sources_text, id_map = _format_sources(chunks)
        user_message = f"Sources:\n\n{sources_text}\n\nQuestion: {query}"

        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_message}],
            output_config={"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
        )
        if not self.model.startswith("claude-haiku"):
            kwargs["thinking"] = {"type": "disabled"}

        response = self._client.messages.create(**kwargs)
        text_block = next(b for b in response.content if b.type == "text")
        payload = json.loads(text_block.text)

        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
        )
        cited = [id_map[sid] for sid in payload.get("cited_source_ids", []) if sid in id_map]
        return GenerationResult(
            answer=payload["answer"],
            answerable=payload["answerable"],
            cited_chunk_ids=cited,
            usage=usage,
        )


def build_generator(mock_mode: bool, model: str, max_tokens: int, api_key: str | None = None):
    if mock_mode:
        return MockGenerator()
    return RealGenerator(model=model, max_tokens=max_tokens, api_key=api_key)
