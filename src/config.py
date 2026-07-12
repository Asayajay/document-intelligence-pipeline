"""Loads config.yaml plus environment overrides. Import get_settings()
rather than reading the YAML directly, everywhere else in the codebase."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
load_dotenv(CONFIG_PATH.parent / ".env")


class OCRConfig(BaseModel):
    lang: str
    psm: int
    oem: int
    render_dpi: int


class PreprocessingConfig(BaseModel):
    deskew: bool
    denoise: bool
    binarize: bool
    contrast_normalize: bool


class LayoutConfig(BaseModel):
    header_font_size_ratio: float
    column_gap_fraction: float


class ChunkingConfig(BaseModel):
    max_chunk_tokens: int
    chunk_overlap_tokens: int


class EmbeddingConfig(BaseModel):
    model: str


class VectorstoreConfig(BaseModel):
    persist_dir: str
    collection: str


class RetrievalConfig(BaseModel):
    top_k: int


class GenerationConfig(BaseModel):
    model: str
    allowed_models: list[str]
    max_tokens: int


class PriceRate(BaseModel):
    input: float
    output: float


class EstimateConfig(BaseModel):
    avg_input_tokens_per_query: int
    avg_output_tokens_per_query: int


class BatchEvalConfig(BaseModel):
    hard_cap_queries: int


class Settings(BaseModel):
    ocr: OCRConfig
    preprocessing: PreprocessingConfig
    layout: LayoutConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vectorstore: VectorstoreConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    pricing_usd_per_million_tokens: dict[str, PriceRate]
    estimate: EstimateConfig
    batch_eval: BatchEvalConfig

    anthropic_api_key: str | None = None
    mock_mode: bool = False


@lru_cache
def get_settings() -> Settings:
    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f)
    return Settings(
        **raw,
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        mock_mode=os.environ.get("MOCK_MODE", "false").lower() in ("1", "true", "yes"),
    )
