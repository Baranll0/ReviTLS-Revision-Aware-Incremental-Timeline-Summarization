"""ReviTLS-Fast: date resolution, model-free selection, conflict links and repair with a scripted reader."""

from datetime import date
from typing import Any

import pytest

from revitls.config import load_config
from revitls.fast.dates import explicit_dates, resolve_dates
from revitls.fast.pipeline import FastReviTLS
from revitls.schemas import Article

PUB = date(2011, 3, 9)  # a Wednesday


@pytest.mark.parametrize("text, expected", [
    ("The rig exploded on 20 April 2010 .", [date(2010, 4, 20)]),
    ("Talks began on Tuesday and ended yesterday.", [date(2011, 3, 8)]),
    ("Voting is due on Friday.", [date(2011, 3, 11)]),
    ("It happened on Dec. 28.", [date(2010, 12, 28)]),
    ("The review took place on 11 May 2010, not 14 May 2010.", [date(2010, 5, 11)]),
    ("Troops may 5 times enter; every Monday they march 2 miles.", []),
    ("On February 30 nothing happened.", []),
])
def test_resolve_dates(text: str, expected: list[date]) -> None:
    assert resolve_dates(text, PUB) == expected


def test_explicit_dates_ignore_weekdays_and_denied_dates() -> None:
    assert explicit_dates("On Monday they said it was 11 May 2010, not 14 May 2010", PUB) == {date(2010, 5, 11)}


def _article(i: int, day: int, text: str, month: int = 3) -> Article:
    return Article(article_id=f"a{i}", topic="t", title="Report", content=text, publish_date=date(2011, month, day))


class Reader:
    """Answers each prompt with the prepared record of every report shown."""

    def __init__(self, records: dict[str, dict[str, Any]]) -> None:
        self.records, self.calls = records, 0

    def complete_json_safe(self, system: str, prompt: str, default: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        lines = [x for x in prompt.splitlines() if x.startswith("[")]
        return {"reports": [
            {"id": i, "occurred": True, "certainty": "reported", **next(r for k, r in self.records.items() if k in line)}
            for i, line in enumerate(lines)
        ]}


def _run(articles: list[Article], records: dict[str, dict[str, Any]], resolver: Any = "z3") -> tuple[list[Any], Reader]:
    reader = Reader(records)
    fast = FastReviTLS(load_config("configs/revitls_fast.yaml"), reader, reader)
    fast.prepare(articles, 20)
    return fast.finish(resolver)[0], reader


FLOOD = [
    _article(1, 1, "The health ministry said 40 people were injured in the flood at the Marden dam."),
    _article(2, 1, "Local radio reported that the health ministry said 40 people were injured in the flood at the Marden dam."),
    _article(3, 6, "The health ministry revised its earlier report and now says 75 people were injured in the flood at the Marden dam."),
]
FLOOD_READING = {"revised": {"counts": {"injured": "75"}, "corrects": [0, 1], "statement": "75 people were injured in the flood."},
                 "40 people": {"counts": {"injured": "40"}}}


def test_figure_is_corrected_with_its_copies() -> None:
    pytest.importorskip("z3")
    timeline, reader = _run(FLOOD, FLOOD_READING)
    text = " ".join(e.summary for e in timeline)
    assert reader.calls == 1 and "75" in text and "40" not in text
    assert timeline[0].event_date == date(2011, 3, 1)


def test_without_graph_no_model_call_and_old_figure_stays() -> None:
    timeline, reader = _run(FLOOD, FLOOD_READING, None)
    assert reader.calls == 0 and "40 people" in " ".join(e.summary for e in timeline)


def test_denied_event_leaves_the_timeline() -> None:
    pytest.importorskip("z3")
    denial = "The harbour office found no evidence of a gas leak at the Marden terminal."
    timeline, _ = _run(
        [_article(1, 1, "Social media users claimed a gas leak had occurred at the Marden terminal."), _article(2, 9, denial)],
        {"no evidence": {"occurred": False, "quote": denial, "certainty": "official", "corrects": [0]}, "claimed": {"certainty": "unconfirmed"}})
    assert "gas leak" not in " ".join(e.summary for e in timeline)


def test_date_is_corrected() -> None:
    pytest.importorskip("z3")
    timeline, _ = _run(
        [_article(1, 14, "The transport ministry held its safety review at the Marden warehouse on 14 March 2011."),
         _article(2, 21, "Correction: the safety review at the Marden warehouse took place on 11 March 2011, not 14 March 2011.")],
        {"Correction": {"date": "2011-03-11", "corrects": [0], "statement": "The safety review took place at the warehouse."},
         "held its": {"date": "2011-03-14"}})
    # 11 March precedes the first article, so only the repaired state can carry it.
    assert [e.event_date for e in timeline] == [date(2011, 3, 11)]


def test_wrong_day_left_in_the_text_is_repaired_and_never_scored_as_solved() -> None:
    pytest.importorskip("z3")
    from types import SimpleNamespace

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_chain_comparison import score

    # The wrong day precedes the first article, so the sentence is filed under its publication day.
    articles = [_article(1, 11, "The transport ministry held its safety review at the Marden warehouse on 9 March 2011."),
                _article(2, 21, "Correction: the safety review at the Marden warehouse took place on 11 March 2011, not 9 March 2011.")]
    records = {"Correction": {"date": "2011-03-11", "corrects": [0], "statement": "The safety review took place at the warehouse."},
               "held its": {"date": "2011-03-09"}}
    case = SimpleNamespace(is_negative=False, kind="revision", stale_fact_substring="2011-03-09", expected_final_fact="2011-03-11", revision_type="DATE_CORRECTION")
    before, after = _run(articles, records, None)[0], _run(articles, records)[0]
    assert "on 9 March" in " ".join(e.summary for e in before) and "on 9 March" not in " ".join(e.summary for e in after)
    assert not score(before, case)["strict"] and score(after, case)["strict"]


def test_reads_are_capped_by_the_number_of_articles() -> None:
    names = ("Alder", "Birch", "Cedar", "Dorne")
    arts, k = [], 0
    for name in names:
        for day, n in ((1, 40), (6, 75)):
            k += 1
            lead = "revised its earlier report: " if n == 75 else ""
            arts.append(_article(k, day, f"{name} council {lead}{n} {name.lower()} houses burned near {name} mill."))
    _, reader = _run(arts, {"houses": {"counts": {"houses": "40"}}}, "weighted")
    assert reader.calls == 1


def test_burst_score_prefers_recalled_and_isolated_days():
    from datetime import timedelta

    from revitls.fast.select import DayPool, rank_days

    start = date(2020, 1, 1)
    pools = {start + timedelta(days=k): DayPool(start + timedelta(days=k), votes=10) for k in range(5)}  # one busy week
    lone, recalled = date(2020, 6, 1), date(2020, 9, 1)
    pools[lone] = DayPool(lone, votes=8)
    pools[recalled] = DayPool(recalled, votes=8, recalls=4)
    assert rank_days(pools)[0] == start
    assert rank_days(pools, "burst")[:2] == [recalled, lone]
