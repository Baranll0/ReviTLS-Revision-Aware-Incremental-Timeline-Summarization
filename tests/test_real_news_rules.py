"""Rules of v4.1, each taken from an error seen in the first real-model run (outputs/v4)."""

import pytest

from revitls.config import load_config
from revitls.fast.pipeline import FastReviTLS
from revitls.graph.reconciler import _figure, _is_addition
from revitls.graph.solver import SolverClaim, Weights, solve
from revitls.schemas import Article

pytest.importorskip("z3")


@pytest.mark.parametrize("raw, figure", [
    ("5,000 barrels (210,000 gallons)", "5000"),
    ("12,000 to 19,000 barrels", "12000 19000"),
    ("12,000 barrels per day (504,000 gallons/1.9 million liters) to 19,000 bpd (798,000 gallons)", "12000 19000"),
    ("120", "120"),
    ("2.5 million", "2.5"),
    ("3 dead, 40 hurt", ""),
    ("dozens", ""),
])
def test_figure(raw, figure):
    assert _figure(raw) == figure


def test_addition_is_not_a_new_total():
    assert _is_addition("The council said a further 7,429 passengers were stranded.", "7429")
    assert _is_addition("Rescuers found 12 more bodies.", "12")
    assert not _is_addition("The toll rose to 7,429, and a further 7,429 were hurt.", "7429")
    assert not _is_addition("In all 7,429 passengers were stranded.", "7429")


def test_uncontested_detail_does_not_shield_an_outdated_figure():
    claims = [
        SolverClaim(0, 0, {"occurred": "true", "count:killed": "62", "cause": "a raid"}),
        SolverClaim(1, 1, {"occurred": "true", "count:killed": "62"}),
        SolverClaim(2, 2, {"occurred": "true", "count:killed": "145"}, corrects=(0, 1)),
    ]
    assert solve(claims, "z3", Weights(contested_only=True)).accepted["count:killed"] == "145"


def test_a_withdrawal_without_a_figure_keeps_its_weight():
    claims = [
        SolverClaim(0, 0, {"occurred": "true", "count:hurt": "80"}, "official"),
        SolverClaim(1, 1, {"occurred": "true", "count:hurt": "95"}, "official", (0,)),
        SolverClaim(2, 2, {"occurred": "true"}, "official", (1,)),
    ]
    assert solve(claims, "z3", Weights(contested_only=True)).accepted["count:hurt"] == "80"


class Reader:
    def __init__(self, reports):
        self.reports = reports

    def complete_json_safe(self, *_):
        return {"reports": self.reports}


def _run(texts, reports, config="configs/revitls_fast_v41.yaml"):
    arts = [Article(article_id=f"a{i}", topic="t", title="News", content=t, publish_date=d) for i, (d, t) in enumerate(texts)]
    llm = Reader(reports)
    return [f"{e.event_date} {e.summary}" for e in FastReviTLS(load_config(config), llm, llm).run_stream(arts, 20)[0]]


WAVES = [
    ("2030-05-02", "The council said 2,526 passengers were stranded by the flood at the radio tower in Kestrel Point."),
    ("2030-05-20", "A second flood hit the radio tower in Kestrel Point and the council said a further 7,429 passengers were stranded."),
]


def _row(i, **kw):
    return {"id": i, "same_incident": True, "occurred": True, "counts": {}, "certainty": "official", "corrects": [], "statement": "", **kw}


def test_second_wave_does_not_replace_the_first():
    out = " ".join(_run(WAVES, [_row(0, counts={"passengers stranded": "2,526"}), _row(1, counts={"passengers stranded": "7,429"})]))
    assert "2,526" in out and "7,429" in out


def test_correction_counts_even_if_every_report_is_called_another_incident():
    texts = [
        ("2030-05-02", "The council said 256 children were killed by shelling in the town of Kestrel Point."),
        ("2030-05-09", "Correction: the council now says 307 children were killed by shelling in the town of Kestrel Point."),
    ]
    rows = [
        _row(0, same_incident=False, counts={"children killed": "256"}),
        _row(1, same_incident=False, counts={"children killed": "307"}, corrects=[0], statement="The council says 307 children were killed."),
    ]
    new, old = " ".join(_run(texts, rows)), " ".join(_run(texts, rows, "configs/revitls_fast.yaml"))
    assert "307" in new and "256" not in new
    assert "256" in old  # v4 is unchanged


def test_day_moves_only_with_a_correction():
    texts = [
        ("2011-06-20", "Protesters filled Harbour Square in Kestrel Point on 1 June 2011 for the anniversary march, the council said."),
        ("2011-06-21", "Protesters filled Harbour Square in Kestrel Point on 2 June 2011 for the anniversary march, the council said."),
    ]
    rows = [_row(0, date="2011-06-01"), _row(1, date="2011-06-02")]
    assert "on 1 June" in " ".join(_run(texts, rows))
    assert "on 1 June" not in " ".join(_run(texts, rows, "configs/revitls_fast.yaml"))  # v4 moved it
    rows[1]["corrects"] = [0]
    assert _run(texts, rows)[0].startswith("2011-06-02")
