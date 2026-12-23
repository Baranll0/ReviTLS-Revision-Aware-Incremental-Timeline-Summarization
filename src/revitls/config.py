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
    # True: end generation where the trailing "rationale" field would start. With greedy decoding every
    # field before it is unchanged; only the free-text explanation is lost.
    stop_before_rationale: bool = False
    # Concurrent extraction requests in Phase 1. Needs a matching OLLAMA_NUM_PARALLEL on the server.
    parallel_requests: int = Field(default=1, ge=1)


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
    # and lets a bare date gap fire only when no state on the claim's own date matches better and
    # either the article looks back (published more than implicit_probe_lookback_days after the
    # claimed event date) or the state is a near-duplicate (implicit_probe_date_sim).
    implicit_probe_mode: Literal["loose", "strict"] = "loose"
    implicit_probe_date_sim: float = 0.85
    implicit_probe_lookback_days: int = Field(default=7, ge=0)
    # False (frozen): one verifier call per candidate state, up to three. True: one call over the shortlist.
    revision_single_call: bool = False
    revision_candidate_k: int = Field(default=3, ge=1)
    # True: after a verified revision, fold duplicates of the superseded state into the corrected one.
    # A duplicate is an ACTIVE state within sibling_date_gap_days of the superseded date whose cosine to
    # the superseded summary is >= sibling_sim, sharing an entity word and reporting no different number.
    merge_stale_siblings: bool = False
    sibling_sim: float = 0.90
    sibling_date_gap_days: int = Field(default=1, ge=0)


class VerifierConfig(BaseModel):
    # "llm" (frozen): the verifier model writes the evidence-search queries.
    # "lexical": queries are built from state entities and claim facts, with no model call.
    query_mode: Literal["llm", "lexical"] = "llm"
    enable_targeted_verification: bool = True
    max_verification_questions: int = 3
    max_evidence_docs: int = 10


class GraphConfig(BaseModel):
    """v3 claim graph. Off by default, which leaves v2 and the frozen system unchanged."""

    enabled: bool = False
    # "z3" solves the constraints; the others are ablations on the same graph and extraction.
    resolver: Literal["z3", "latest", "majority", "weighted"] = "z3"
    sim: float = 0.65
    window_days: int = Field(default=90, ge=0)
    max_claims: int = Field(default=8, ge=2)  # bounded by the reader's context and output length
    # A correction-worded claim is linked to at most this many similar earlier claims without a typed conflict.
    correction_links: int = Field(default=3, ge=0)
    # Cause sentences this alike name the same cause; article texts this alike are copies of one report.
    same_text_jaccard: float = 0.60
    # What the reader sees of an article: its first 500 characters, or the sentences closest to the claim.
    # Articles of up to 500 characters are shown whole either way.
    reader_excerpt: Literal["head", "relevant"] = "head"
    # Also link reports that repeat a disputed number, and recognise newsroom wording such as "up from an
    # earlier estimate of". Needed on real news, where outlets go on printing the old figure.
    news_links: bool = False
    # Also ask the reader for the incident's day and correct it. Used by ReviTLS-Fast, which has no Phase 2.
    reader_dates: bool = False
    # Rules added after the first run on real news (v4.1): ranges and bracketed conversions are figures; a report and
    # the one it corrects are one incident; "a further 300" is no new total; only contested attributes add weight;
    # a day moves only if a report corrects it; repeats of a rejected figure leave the timeline.
    real_news_rules: bool = False


class TimelineConfig(BaseModel):
    default_num_dates: int = 20
    exclude_retracted: bool = True
    deduplicate_dates: bool = False
    w_corroboration: float = 0.55
    w_revised: float = 0.15
    w_slots: float = 0.30


class FastConfig(BaseModel):
    """ReviTLS-Fast: days and sentences are chosen without a model; the model reads only conflicting reports."""

    sentences_per_day: int = Field(default=2, ge=1)
    # "votes": articles naming the day. "burst": also counts later recalls and discounts days inside a busy period.
    day_score: Literal["votes", "burst"] = "votes"
    lead_weight: float = Field(default=0.0, ge=0)  # preference for sentences near the top of an article, long collections only
    # Conflict groups the model may read: one per this many articles, at least one.
    articles_per_read: int = Field(default=100, ge=1)
    # tf-idf cosines between two sentences, numbers excluded.
    figure_sim: float = 0.08  # figures for the same noun, the later report worded as a correction
    link_sim: float = 0.2  # any other conflict
    strong_sim: float = 0.25  # figures or dates of reports that carry no correction wording
    copy_sim: float = 0.75  # the same report repeated
    links_per_sentence: int = Field(default=7, ge=1)
    reader: Literal["verifier", "extractor"] = "verifier"  # 14B or 7B


class ReviTLSConfig(BaseModel):
    fast: FastConfig = Field(default_factory=FastConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    verifier_llm: LLMConfig | None = None
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    timeline: TimelineConfig = Field(default_factory=TimelineConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)


def load_config(path: str | Path) -> ReviTLSConfig:
    """Load configuration from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ReviTLSConfig.model_validate(raw)
