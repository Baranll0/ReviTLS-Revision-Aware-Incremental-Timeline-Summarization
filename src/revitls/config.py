"""Typed configuration loader for ReviTLS."""

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen2.5:7b-instruct-q4_K_M"
    temperature: float = 0.0
    max_tokens: int = 1024


class EmbeddingConfig(BaseModel):
    model_name: str = "BAAI/bge-base-en-v1.5"
    device: str = "cuda"
    normalize: bool = True


class RetrievalConfig(BaseModel):
    top_k_clusters: int = 10
    routine_candidate_k: int = Field(default=3, ge=1)
    allow_cross_date: bool = True
    max_date_window_days: int = 90
    routine_window_days: int = 0
    similarity_threshold: float = 0.45
    strict_temporal_gate: bool = False
    cross_encoder_model: str | None = None
    corroboration_bonus: float = 0.12
    # Structural revision probe (rho_struct): flag a routine claim as a revision candidate when a
    # similar cross-date state reports a different value for the same measure or a nearby event date.
    implicit_probe: bool = False
    implicit_probe_sim: float = 0.70
    implicit_probe_date_gap_days: int = 7
    # "loose" is the frozen 23 Nov 2026 probe. "strict" additionally requires a shared entity,
    # and lets a bare date gap fire only for a near-duplicate state (implicit_probe_date_sim)
    # when the claim has no similar state on its own date.
    implicit_probe_mode: Literal["loose", "strict"] = "loose"
    implicit_probe_date_sim: float = 0.85
    # False (frozen): one verifier call per candidate state, up to three. True: one call over the shortlist.
    revision_single_call: bool = False
    revision_candidate_k: int = Field(default=3, ge=1)


class VerifierConfig(BaseModel):
    # "llm" (frozen): the verifier model writes the evidence-search queries.
    # "lexical": queries are built from state entities and claim facts, with no model call.
    query_mode: Literal["llm", "lexical"] = "llm"
    enable_targeted_verification: bool = True
    max_verification_questions: int = 3
    max_evidence_docs: int = 10


class TimelineConfig(BaseModel):
    default_num_dates: int = 20
    exclude_retracted: bool = True
    deduplicate_dates: bool = False
    w_corroboration: float = 0.55
    w_revised: float = 0.15
    w_slots: float = 0.30


class ReviTLSConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    verifier_llm: LLMConfig | None = None
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    timeline: TimelineConfig = Field(default_factory=TimelineConfig)


def load_config(path: str | Path) -> ReviTLSConfig:
    """Load configuration from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ReviTLSConfig.model_validate(raw)
