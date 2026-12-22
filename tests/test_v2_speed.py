"""Tests for the opt-in v2 speed switches: strict probe, single-call revision path, lexical queries.

Every switch defaults to the frozen 23 Nov 2026 behaviour; these tests cover both settings.
"""

from datetime import date
from typing import Any

from revitls.config import ReviTLSConfig, VerifierConfig
from revitls.pipeline.runner import ReviTLSPipeline
from revitls.pipeline.verifier import TargetedVerifier
from revitls.schemas import Article, EventState, EventStatus, ExtractedEvent

from tests.test_pipeline_logic import _HashEmb, _Scripted, _ScriptedImplicit


def _cfg(mode: str = "loose") -> ReviTLSConfig:
    cfg = ReviTLSConfig()
    cfg.verifier_llm = cfg.llm
    cfg.retrieval.similarity_threshold = 0.0
    cfg.retrieval.strict_temporal_gate = True
    cfg.retrieval.cross_encoder_model = None
    cfg.retrieval.implicit_probe = True
    cfg.retrieval.implicit_probe_sim = 0.3
    cfg.retrieval.implicit_probe_mode = mode  # type: ignore[assignment]
    cfg.embedding.device = "cpu"
    return cfg


def _claim(summary: str, d: date, entities: list[str]) -> ExtractedEvent:
    return ExtractedEvent(source_article_id="n", publish_date=d, event_date=d, summary=summary, entities=entities)


def _state(cid: str, summary: str, d: date, entities: list[str]) -> EventState:
    return EventState(
        cluster_id=cid, topic="t", event_date=d, canonical_summary=summary, status=EventStatus.ACTIVE,
        entities=entities, corroboration_count=1, last_updated=d, supporting_article_ids=[cid],
    )


def _probe(mode: str, states: list[EventState], claim: ExtractedEvent, date_sim: float = 0.85) -> bool:
    cfg = _cfg(mode)
    cfg.retrieval.implicit_probe_date_sim = date_sim
    emb = _HashEmb()
    pipe = ReviTLSPipeline(cfg, llm=_Scripted(), embedder=emb, verifier_llm=_Scripted())
    for st in states:
        pipe.memory.add_or_update(st, emb.encode(st.canonical_summary))
    art = Article(article_id="n", topic="t", title=claim.summary, content="x", publish_date=claim.publish_date)
    return pipe._implicit_probe(art, claim)


def test_default_config_keeps_frozen_behaviour() -> None:
    cfg = ReviTLSConfig()
    assert cfg.retrieval.implicit_probe_mode == "loose"
    assert cfg.retrieval.revision_single_call is False
    assert cfg.verifier.query_mode == "llm"


def test_strict_probe_ignores_nearby_date_when_claim_has_same_day_twin() -> None:
    d = date(2020, 1, 5)
    states = [
        _state("old", "Rescue teams search the harbour area", date(2020, 1, 3), ["Harbour"]),
        _state("twin", "Rescue teams search the harbour area", d, ["Harbour"]),
    ]
    claim = _claim("Rescue teams search the harbour area", d, ["Harbour"])
    assert _probe("loose", states, claim) is True
    assert _probe("strict", states, claim) is False


def test_strict_probe_keeps_date_correction_of_near_duplicate() -> None:
    states = [_state("old", "The summit was held in the capital", date(2020, 1, 3), ["Summit"])]
    claim = _claim("The summit was held in the capital", date(2020, 1, 5), ["Summit"])
    assert _probe("strict", states, claim) is True
    # A merely related neighbour (below the near-duplicate threshold) no longer fires on a date gap alone.
    assert _probe("strict", states, claim, date_sim=1.01) is False


def test_strict_probe_requires_shared_entity_for_measure_conflict() -> None:
    d = date(2020, 1, 1)
    claim = _claim("Officials said 3400 passengers were stranded", date(2020, 1, 20), ["Port"])
    same = [_state("a", "Officials said 579 passengers were stranded", d, ["Port"])]
    other = [_state("a", "Officials said 579 passengers were stranded", d, ["Airport"])]
    assert _probe("strict", same, claim) is True
    assert _probe("loose", other, claim) is True
    assert _probe("strict", other, claim) is False


def test_strict_probe_still_catches_cue_free_numeric_correction_end_to_end() -> None:
    pipe = ReviTLSPipeline(_cfg("strict"), llm=_ScriptedImplicit(), embedder=_HashEmb(), verifier_llm=_ScriptedImplicit())
    arts = [
        Article(article_id="a1", topic="t", title="Plant report: 579 passengers stranded", content="x", publish_date=date(2020, 1, 1)),
        Article(article_id="a2", topic="t", title="Plant report now says 3400 passengers stranded", content="x", publish_date=date(2020, 1, 20)),
    ]
    pipe.run_stream(arts, num_dates=10)
    diag = pipe.last_diagnostics
    assert diag["actions"]["REVISE_CONFLICT"] == 1  # type: ignore[index]
    assert diag["rho_struct_measure_hits"] >= 1


class _Counting(_Scripted):
    """Revision articles revise whichever candidate mentions 'target'; counts classifier calls."""

    def __init__(self) -> None:
        self.classifier_calls = 0
        self.query_calls = 0

    def complete_json(self, s: str, u: str) -> dict[str, Any]:
        if "Generate up to" in u:
            self.query_calls += 1
        if "Classify the relation" in s:
            self.classifier_calls += 1
            if "Ranked candidate states" in u:
                if "Correction" not in u.split("Incoming Summary:")[1].splitlines()[0]:
                    return {"candidate_index": -1, "action": "NEW_EVENT"}
                blocks = u.split("Candidate ")[1:]
                idx = next((i for i, b in enumerate(blocks) if "target" in b.split("Summary:")[1].splitlines()[0]), -1)
                return {"candidate_index": idx, "action": "REVISE_CONFLICT" if idx >= 0 else "NEW_EVENT", "revision_type": "NUMERIC_FACT"}
            inc = u.split("Incoming Summary:")[-1].splitlines()[0]
            existing = u.split("Existing Summary:")[1].splitlines()[0]
            hit = "Correction" in inc and "target" in existing
            return {"action": "REVISE_CONFLICT" if hit else "NEW_EVENT", "revision_type": "NUMERIC_FACT", "rationale": ""}
        return super().complete_json(s, u)


def _revision_run(single_call: bool, query_mode: str = "llm") -> tuple[_Counting, ReviTLSPipeline]:
    cfg = _cfg()
    cfg.retrieval.implicit_probe = False
    cfg.retrieval.revision_single_call = single_call
    cfg.verifier.query_mode = query_mode  # type: ignore[assignment]
    llm = _Counting()
    pipe = ReviTLSPipeline(cfg, llm=_Counting(), embedder=_HashEmb(), verifier_llm=llm, defer_phase2=True)
    arts = [
        Article(article_id="a1", topic="t", title="Plant alpha report", content="x", publish_date=date(2020, 1, 1)),
        Article(article_id="a2", topic="t", title="Plant beta report", content="x", publish_date=date(2020, 1, 2)),
        Article(article_id="a3", topic="t", title="Plant target report", content="x", publish_date=date(2020, 1, 3)),
        Article(article_id="a4", topic="t", title="Correction: Plant report", content="x", publish_date=date(2020, 1, 9)),
    ]
    pipe.run_stream(arts, num_dates=10)
    return llm, pipe


def test_single_call_revision_path_reaches_same_state_with_one_classifier_call() -> None:
    loose_llm, loose = _revision_run(single_call=False)
    single_llm, single = _revision_run(single_call=True)
    assert loose.last_diagnostics["actions"]["REVISE_CONFLICT"] == 1  # type: ignore[index]
    assert single.last_diagnostics["actions"]["REVISE_CONFLICT"] == 1  # type: ignore[index]
    revised = lambda p: sorted(s.supporting_article_ids[0] for s in p.memory.all_states() if s.status == EventStatus.REVISED)  # noqa: E731
    assert revised(loose) == revised(single) == ["a3"]
    assert single_llm.classifier_calls == 1
    assert loose_llm.classifier_calls >= single_llm.classifier_calls


def test_lexical_query_mode_makes_no_model_call() -> None:
    class _Boom:
        def complete_json(self, s: str, u: str) -> dict[str, Any]:
            raise AssertionError("lexical query mode must not call the model")

    d = date(2020, 1, 1)
    verifier = TargetedVerifier(_Boom(), VerifierConfig(query_mode="lexical"))  # type: ignore[arg-type]
    claim = _claim("3400 passengers stranded", d, ["Port Authority"])
    claim.key_facts = {"passengers": "3400"}
    queries = verifier.generate_verification_queries(_state("a", "579 passengers stranded", d, ["Harbour"]), claim)
    assert queries == ["Harbour", "Port Authority", "passengers 3400"]

    llm, pipe = _revision_run(single_call=True, query_mode="lexical")
    assert llm.query_calls == 0
    assert pipe.last_diagnostics["actions"]["REVISE_CONFLICT"] == 1  # type: ignore[index]


class _WrongFirst(_Counting):
    """Shortlist call picks a cross-date state with CORROBORATE (gate rejects it)."""

    def complete_json(self, s: str, u: str) -> dict[str, Any]:
        if "Classify the relation" in s and "Ranked candidate states" in u:
            self.classifier_calls += 1
            blocks = u.split("Candidate ")[1:]
            idx = next(i for i, b in enumerate(blocks) if "target" not in b.split("Summary:")[1].splitlines()[0])
            return {"candidate_index": idx, "action": "CORROBORATE", "revision_type": None}
        return super().complete_json(s, u)


def test_single_call_falls_back_to_remaining_candidates_when_gate_rejects_choice() -> None:
    cfg = _cfg()
    cfg.retrieval.implicit_probe = False
    cfg.retrieval.revision_single_call = True
    pipe = ReviTLSPipeline(cfg, llm=_Counting(), embedder=_HashEmb(), verifier_llm=_WrongFirst())
    arts = [
        Article(article_id="a1", topic="t", title="Plant alpha report", content="x", publish_date=date(2020, 1, 1)),
        Article(article_id="a3", topic="t", title="Plant target report", content="x", publish_date=date(2020, 1, 3)),
        Article(article_id="a4", topic="t", title="Correction: Plant report", content="x", publish_date=date(2020, 1, 9)),
    ]
    pipe.run_stream(arts, num_dates=10)
    states = pipe.memory.all_states()
    assert len(states) == 2  # no duplicate state opened for the correction
    assert [s.supporting_article_ids[0] for s in states if s.status == EventStatus.REVISED] == ["a3"]


def test_strict_probe_matches_entities_by_shared_word() -> None:
    d = date(2020, 1, 1)
    claim = _claim("Officials said 3400 passengers were stranded", date(2020, 1, 20), ["the Port Authority"])
    states = [_state("a", "Officials said 579 passengers were stranded", d, ["Port Authority of Izmir"])]
    assert _probe("strict", states, claim) is True
