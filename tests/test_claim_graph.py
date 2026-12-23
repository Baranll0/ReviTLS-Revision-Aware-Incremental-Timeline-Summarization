"""v3: conflict edges, the constraint solver and how its decision reaches the event states."""

import sys
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from revitls.config import GraphConfig
from revitls.graph.builder import ClaimNode, components, conflict_edges, denies_occurrence
from revitls.graph.reconciler import ClaimGraphReconciler
from revitls.graph.solver import SolverClaim, solve
from revitls.pipeline.state_manager import EventStateManager
from revitls.revisions.multisource import generate_multisource_suite
from revitls.schemas import Article, EventState, EventStatus, ExtractedEvent, RevisionAction, RevisionRecord

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("z3")


class SameVector:
    """Every text is similar to every other; the typed rules alone must decide."""

    def encode(self, texts: Any, normalize_embeddings: bool = True) -> np.ndarray:
        return np.array([1.0, 0.0]) if isinstance(texts, str) else np.array([[1.0, 0.0]] * len(texts))


class Reader:
    def __init__(self, reports: list[dict[str, Any]]) -> None:
        self.reports, self.calls = reports, 0

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls += 1
        return {"reports": deepcopy(self.reports)}


def _setup(bodies: list[str], gap: int = 10):
    arts = [Article(article_id=f"a{i}", topic="t", title="Fire in Pellam", content=b, publish_date=date(2020, 1, 1) + timedelta(days=gap * i))
            for i, b in enumerate(bodies)]
    claims = [ExtractedEvent(source_article_id=a.article_id, publish_date=a.publish_date, event_date=a.publish_date,
                             summary=a.content, entities=["Pellam"]) for a in arts]
    mgr = EventStateManager()
    states = [mgr.create_state(f"e{i}", "t", c) for i, c in enumerate(claims)]
    return arts, claims, states, mgr


def _run(bodies: list[str], reports: list[dict[str, Any]], method: str = "z3", gap: int = 10):
    arts, claims, states, mgr = _setup(bodies, gap)
    reader = Reader(reports)
    out, diag = ClaimGraphReconciler(GraphConfig(enabled=True), reader, SameVector(), mgr).reconcile(states, arts, claims, method)  # type: ignore[arg-type]
    return out, diag, reader


# --- solver -----------------------------------------------------------------------------------------

def test_official_later_cause_wins_and_unconfirmed_later_cause_does_not() -> None:
    early = SolverClaim(0, 0, {"cause": "x", "occurred": "true"}, "reported")
    assert solve([early, SolverClaim(1, 1, {"cause": "y", "occurred": "true"}, "official")]).accepted["cause"] == "y"
    official = SolverClaim(0, 0, {"cause": "x"}, "official")
    rumour = SolverClaim(1, 1, {"cause": "y"}, "unconfirmed", corrects=(0,))
    assert solve([official, rumour]).accepted["cause"] == "x"
    assert solve([official, rumour], "latest").accepted["cause"] == "y"


def test_equal_officials_are_settled_by_recency() -> None:
    claims = [SolverClaim(0, 0, {"count:n": "1"}, "official"), SolverClaim(1, 1, {"count:n": "2"}, "official")]
    assert solve(claims).accepted == {"count:n": "2"}


def test_copies_do_not_outvote_one_official_report() -> None:
    claims = [SolverClaim(0, 0, {"cause": "x"}, "unconfirmed")]
    claims += [SolverClaim(i, i, {"cause": "x"}, "reported", copy_of=0) for i in (1, 2, 3)]
    claims += [SolverClaim(4, 4, {"cause": "y"}, "official")]
    assert solve(claims).accepted["cause"] == "y"
    assert solve(claims, "majority").accepted["cause"] == "x"


def test_withdrawn_correction_reinstates_the_original_only_with_constraints() -> None:
    claims = [
        SolverClaim(0, 0, {"count:n": "100"}, "official"),
        SolverClaim(1, 1, {"count:n": "250"}, "official", corrects=(0,)),
        SolverClaim(2, 2, {}, "official", corrects=(1,)),
    ]
    assert solve(claims).accepted == {"count:n": "100"}
    for rule in ("latest", "majority", "weighted"):
        assert solve(claims, rule).accepted == {"count:n": "250"}  # type: ignore[arg-type]


def test_an_incident_that_did_not_occur_has_no_other_facts() -> None:
    claims = [SolverClaim(0, 0, {"occurred": "true", "count:n": "9"}, "unconfirmed"), SolverClaim(1, 1, {"occurred": "false"}, "official")]
    for method in ("z3", "weighted", "latest"):
        assert solve(claims, method).accepted == {"occurred": "false"}  # type: ignore[arg-type]


def test_result_does_not_depend_on_claim_order() -> None:
    claims = [SolverClaim(i, i, {"cause": v}, "reported") for i, v in enumerate("xyzxy")]
    assert solve(claims) == solve(claims[::-1])


# --- graph ------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("text", "denied"), [
    ("Inspectors found no evidence of a dam breach.", True),
    ("The council stated that no prison escape occurred there.", True),
    ("The council said there was no dam breach at the customs hall.", True),
    ("A bridge collapse did not occur.", True),
    ("Users reported a dam breach, but no official confirmation was provided.", False),
    ("The report was not verified by regional outlets.", False),
    ("A lightning strike caused the outage.", False),
])
def test_denial_is_not_lack_of_confirmation(text: str, denied: bool) -> None:
    assert denies_occurrence(text) is denied


def test_edges_are_typed_and_repeats_make_none() -> None:
    arts, claims, *_ = _setup([
        "Early statements blamed a lightning strike for the outage.",
        "Local radio reported that early statements blamed a lightning strike for the outage.",
        "The final report found that a worn drive belt caused the outage.",
        "Inspectors found no evidence of an outage.",
    ])
    nodes = [ClaimNode(i, a, c) for i, (a, c) in enumerate(zip(arts, claims))]
    vecs = np.array([[1.0, 0.0]] * 4)
    kinds = {(e.a, e.b): e.kind for e in conflict_edges(nodes, vecs, GraphConfig())}
    assert kinds == {(0, 2): "cause", (1, 2): "cause", (0, 3): "denial", (1, 3): "denial", (2, 3): "denial"}


def test_groups_never_exceed_the_reader_limit() -> None:
    arts, claims, *_ = _setup([f"{'Inspectors found no evidence of' if i % 2 else 'Users reported'} a dam breach {i}." for i in range(30)], gap=1)
    nodes = [ClaimNode(i, a, c) for i, (a, c) in enumerate(zip(arts, claims))]
    cfg = GraphConfig(max_claims=5)
    groups = components(nodes, conflict_edges(nodes, np.array([[1.0, 0.0]] * 30), cfg), {}, cfg)
    assert groups and max(len(g.nodes) for g in groups) <= 5


def test_growing_toll_on_later_days_is_not_a_conflict() -> None:
    arts, claims, *_ = _setup(["Officials said 100 people died.", "Officials said 250 people died."], gap=3)
    nodes = [ClaimNode(i, a, c) for i, (a, c) in enumerate(zip(arts, claims))]
    assert conflict_edges(nodes, np.array([[1.0, 0.0]] * 2), GraphConfig()) == []


# --- effect on states -------------------------------------------------------------------------------

OLD = "Early statements blamed a lightning strike for the outage in Pellam."
NEW = "The final report found that a worn drive belt caused the outage in Pellam."


def _cause(i: int, cause: str, certainty: str, statement: str = "") -> dict[str, Any]:
    return {"id": i, "same_incident": True, "occurred": True, "cause": cause, "counts": {}, "certainty": certainty,
            "corrects": [], "statement": statement}


def test_superseded_cause_is_folded_into_the_accepted_one() -> None:
    out, diag, _ = _run([OLD, NEW], [_cause(0, "a lightning strike", "reported"), _cause(1, "a worn drive belt", "official")])
    assert [(s.status, s.canonical_summary) for s in out] == [(EventStatus.REVISED, NEW)]
    assert out[0].event_date == date(2020, 1, 1) and set(out[0].supporting_article_ids) == {"a0", "a1"}
    assert diag["groups_revised"] == 1


def test_value_missing_from_the_source_is_ignored() -> None:
    out, _, _ = _run([OLD, NEW], [_cause(0, "a lightning strike", "reported"), _cause(1, "a meteorite impact", "official")])
    assert len(out) == 2 and all(s.status == EventStatus.ACTIVE for s in out)


def test_different_incident_is_left_alone() -> None:
    other = {**_cause(1, "a worn drive belt", "official"), "same_incident": False}
    out, _, _ = _run([OLD, NEW], [_cause(0, "a lightning strike", "reported"), other])
    assert len(out) == 2


def test_retraction_needs_a_verbatim_quote() -> None:
    bodies = ["Users reported a dam breach in Pellam.", "Inspectors found no evidence of a dam breach in Pellam."]
    reports = [{"id": 0, "occurred": True, "certainty": "unconfirmed"},
               {"id": 1, "occurred": False, "quote": "found no evidence of a dam breach", "certainty": "official", "statement": "No dam breach occurred in Pellam."}]
    out, _, _ = _run(bodies, reports)
    assert [s.status for s in out] == [EventStatus.RETRACTED]
    reports[1]["quote"] = "the breach was invented"
    out, _, _ = _run(bodies, reports)
    assert [s.status for s in out] == [EventStatus.ACTIVE] * 2


def test_rewrite_is_skipped_when_no_sentence_is_clean() -> None:
    mixed = "Engineers first suspected a lightning strike but a worn drive belt caused the outage in Pellam."
    reports = [_cause(0, "a lightning strike", "reported"), _cause(1, "a worn drive belt", "official", statement=mixed)]
    out, diag, _ = _run([OLD, mixed], reports)
    assert len(out) == 2 and diag.get("groups_no_clean_text") == 1
    reports[1]["statement"] = "A worn drive belt caused the outage in Pellam."
    out, _, _ = _run([OLD, mixed], reports)
    assert [s.canonical_summary for s in out] == ["A worn drive belt caused the outage in Pellam."]


def test_no_conflict_means_no_model_call() -> None:
    out, diag, reader = _run([OLD, "Early statements blamed a lightning strike for the outage in Pellam again."], [])
    assert reader.calls == 0 and diag["groups"] == 0 and len(out) == 2


def test_multisource_suite_is_deterministic_and_self_consistent() -> None:
    arts, cases = generate_multisource_suite(4, seed=5)
    assert generate_multisource_suite(4, seed=5) == (arts, cases)
    assert len(cases) == 24
    for case in cases:
        text = " ".join(a.content for a in arts if a.article_id.startswith(case.case_id + "_"))
        assert all(v in text for v in case.keep + case.drop)


def test_side_denial_quote_does_not_retract() -> None:
    bodies = ["Users reported a dam breach in Pellam.", "The mayor did not resign after the dam breach in Pellam."]
    reports = [{"id": 0, "occurred": True, "certainty": "unconfirmed"},
               {"id": 1, "occurred": False, "quote": "did not resign", "certainty": "official", "statement": "No resignation."}]
    out, _, _ = _run(bodies, reports)
    assert [s.status for s in out] == [EventStatus.ACTIVE] * 2


def test_date_corrected_in_phase_two_survives_a_merge() -> None:
    arts, claims, states, mgr = _setup([OLD, NEW])
    states[1].event_date = date(2020, 1, 5)
    states[1].revision_history.append(RevisionRecord(
        source_article_id="a1", action=RevisionAction.REVISE_CONFLICT, previous_summary="x", new_summary="y",
        previous_date=date(2019, 12, 30), new_date=date(2020, 1, 5), new_status=EventStatus.REVISED, rationale=""))
    reader = Reader([_cause(0, "a lightning strike", "reported"), _cause(1, "a worn drive belt", "official")])
    out, _ = ClaimGraphReconciler(GraphConfig(enabled=True), reader, SameVector(), mgr).reconcile(states, arts, claims)  # type: ignore[arg-type]
    assert [s.event_date for s in out] == [date(2020, 1, 5)]


def test_pipeline_hook_equals_external_reconcile_and_reaches_the_timeline() -> None:
    from run_heldout_suite import HashEmbedder, StubLLM

    from revitls.config import load_config
    from revitls.graph.reconciler import READER_SYSTEM_PROMPT
    from revitls.pipeline.runner import ReviTLSPipeline

    class LLM(StubLLM):
        def complete_json_safe(self, system_prompt: str, user_prompt: str, default: dict[str, Any]) -> dict[str, Any]:
            if system_prompt != READER_SYSTEM_PROMPT:
                return dict(default)
            return {"reports": [_cause(0, "a lightning strike", "reported"), _cause(1, "a worn drive belt", "official", NEW)]}

    arts = [a.model_copy(update={"title": a.content}) for a in _setup([OLD, NEW])[0]]  # the stub extractor returns the title
    cfg = load_config("configs/hybrid_revitls_v3.yaml")
    cfg.retrieval.cross_encoder_model, cfg.embedding.device, cfg.graph.sim = None, "cpu", 0.0
    v3 = ReviTLSPipeline(cfg, llm=LLM(), embedder=HashEmbedder(), verifier_llm=LLM())
    timeline, states = v3.run_stream(arts[::-1], num_dates=100)
    off = cfg.model_copy(deep=True)
    off.graph.enabled = False
    v2 = ReviTLSPipeline(off, llm=LLM(), embedder=HashEmbedder(), verifier_llm=LLM())
    _, before = v2.run_stream(arts[::-1], num_dates=100)
    v2.graph.cfg = cfg.graph
    ordered, claims = v2.stream_claims
    assert [a.article_id for a in ordered] == [c.source_article_id for c in claims]
    outside, _ = v2.graph.reconcile(deepcopy(before), ordered, claims)

    def key(s: EventState) -> tuple[Any, ...]:
        return s.canonical_summary, s.status, s.event_date, tuple(s.supporting_article_ids)

    assert "lightning" in " ".join(s.canonical_summary for s in before)
    assert [key(s) for s in states] == [key(s) for s in outside]
    shown = " ".join(e.summary for e in timeline)
    assert "drive belt" in shown and "lightning" not in shown
