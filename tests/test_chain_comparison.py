"""Scoring rules of the ReviTLS / LLM-TLS / CHRONOS chain comparison."""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_chain_comparison import chain_articles, score  # noqa: E402

from revitls.revisions.heldout import HeldoutSpec, generate_heldout_suite  # noqa: E402
from revitls.schemas import TimelineEntry  # noqa: E402

ARTICLES, CASES = generate_heldout_suite(HeldoutSpec(seed=20261225))


def _tl(*texts: str) -> list[TimelineEntry]:
    return [TimelineEntry(event_date=date(2020, 1, 1), summary=t) for t in texts]


def _case(kind_prefix: str):
    return next(c for c in CASES if kind_prefix in c.case_id)


def test_retraction_scores_separate_assertion_from_denial() -> None:
    case = _case("retraction_implicit")
    stale = case.stale_fact_substring
    assert score(_tl(f"Users reported {stale}."), case) == {"strict": False, "lenient": False}
    assert score(_tl(f"Inspectors found no evidence of {stale}."), case) == {"strict": False, "lenient": True}
    # A denial in one entry does not excuse a bare assertion in another.
    assert score(_tl(f"Users reported {stale}.", f"There was no evidence of {stale}."), case)["lenient"] is False
    for hedge in ("but no official confirmation was provided", "but the information was not verified by regional outlets"):
        assert score(_tl(f"Users reported {stale}, {hedge}."), case)["lenient"] is False
    assert score(_tl("Council approves new bus lanes."), case) == {"strict": True, "lenient": True}
    assert score([], case) == {"strict": False, "lenient": False}


def test_revision_needs_the_corrected_fact() -> None:
    case = _case("cause_implicit")
    new, old = case.expected_final_fact, case.stale_fact_substring
    assert score(_tl(f"The outage was caused by {new}."), case) == {"strict": True, "lenient": True}
    assert score(_tl(f"The cause was {new}, replacing {old}."), case) == {"strict": False, "lenient": True}
    assert score(_tl(f"Blamed on {old}.", f"Caused by {new}."), case) == {"strict": False, "lenient": False}
    assert score(_tl("An outage occurred."), case) == {"strict": False, "lenient": False}


def test_every_chain_keeps_its_articles_and_a_topic_that_leaks_no_answer() -> None:
    total = 0
    for case in CASES:
        own = chain_articles(ARTICLES, case.case_id)
        total += len(own)
        (topic,) = {a.topic for a in own}
        assert topic != "local news"
        if not case.is_negative:
            facts = [f.lower() for f in (case.stale_fact_substring, case.expected_final_fact) if f]
            assert not any(f in topic.lower() for f in facts)
    assert total == len(ARTICLES)
