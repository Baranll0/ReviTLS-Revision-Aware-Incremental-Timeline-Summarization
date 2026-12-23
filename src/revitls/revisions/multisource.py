"""Seeded suite of incidents on which several sources disagree (fictional places, own wording).

The held-out suite has two values per chain and the later one is always right, so "keep the latest"
solves it once claims are linked. Here the later report is not always right:

late_rumour     an official cause, then an unconfirmed online claim of another cause   -> official stays
relayed_error   a speculative cause relayed by several outlets, then one official one  -> official wins
withdrawn       a count, its correction, then the correction is withdrawn without
                restating the number                                                   -> first count returns
cancelled       a rumoured incident with a casualty count, later shown not to have
                happened                                                               -> retracted
neg_waves       two separate evacuation waves with different counts                    -> both stay
neg_two_events  two different incidents at one site, months apart, different causes    -> both stay

The rules that separate these types were known when the solver was written; report the suite as a
targeted diagnostic, not as an estimate of performance on real news.
"""

import random
from dataclasses import dataclass
from datetime import date, timedelta

from revitls.revisions.heldout import CAUSES, ORGS, PLACES, RUMORS, SITES, UNITS, _fmt_n, _number_pair
from revitls.schemas import Article

KINDS = ("late_rumour", "relayed_error", "withdrawn", "cancelled", "neg_waves", "neg_two_events")
OUTLETS = ("The Harbour Post", "Northern Wire", "Radio Meridian", "The Evening Ledger")


@dataclass(frozen=True)
class MultiCase:
    """``keep`` must appear in the live states, ``drop`` must not."""

    case_id: str
    kind: str
    keep: tuple[str, ...]
    drop: tuple[str, ...]

    @property
    def is_negative(self) -> bool:
        return self.kind.startswith("neg_")


def generate_multisource_suite(n_per_kind: int = 10, seed: int = 20261226) -> tuple[list[Article], list[MultiCase]]:
    rng = random.Random(seed)
    plan = [k for k in KINDS for _ in range(n_per_kind)]
    rng.shuffle(plan)
    articles: list[Article] = []
    cases: list[MultiCase] = []
    places = PLACES * (len(plan) // len(PLACES) + 1)
    rng.shuffle(places)
    for idx, kind in enumerate(plan):
        case_id = f"m{idx:03d}_{kind}"
        place, site = places[idx], rng.choice(SITES)
        org, org2 = rng.sample(ORGS, 2)
        Org, Org2 = org.capitalize(), org2.capitalize()
        d0 = date(2015, 1, 5) + timedelta(days=150 * idx)
        c1, c2 = rng.sample(CAUSES, 2)
        n1, n2 = _number_pair(rng)
        noun, verb = rng.choice(UNITS)
        where = f"the {site} in {place}"
        reports: list[tuple[int, str, str]] = []

        if kind == "late_rumour":
            reports = [
                (0, f"Fire at {place} {site}", f"{Org} confirmed after an inspection that {c1} caused the fire at {where}."),
                (rng.randint(1, 3), f"Inquiry into {place} fire", f"The inquiry led by {org2} also found that {c1} caused the fire at {where}."),
                (rng.randint(8, 25), f"Online posts question {place} fire", f"Anonymous posts on social media claim that {c2} caused the fire at {where}. The posts gave no source."),
            ]
            keep, drop = (c1,), (c2,)
        elif kind == "relayed_error":
            reports = [(0, f"Fire at {place} {site}", f"Unnamed witnesses speculated that {c1} caused the fire at {where}.")]
            for k, outlet in enumerate(rng.sample(OUTLETS, 3)):
                reports.append((k // 2, f"{outlet}: fire at {place} {site}", f"{outlet} reported, citing unnamed witnesses, that {c1} caused the fire at {where}."))
            reports.append((rng.randint(8, 25), f"Report published on {place} fire", f"The investigation by {org} established that {c2} caused the fire at {where}."))
            keep, drop = (c2,), (c1,)
        elif kind == "withdrawn":
            first, second = rng.randint(2, 6), rng.randint(9, 20)
            reports = [
                (0, f"{_fmt_n(n1)} {noun} {verb} in {place}", f"{Org} counted {_fmt_n(n1)} {noun} {verb} after the flood at {where}."),
                (first, f"New {noun} figure for {place}", f"{Org} corrected its count and said {_fmt_n(n2)} {noun} were {verb} after the flood at {where}."),
                (second, f"{place} correction withdrawn", f"{Org} withdrew its correction on the {noun} {verb} after the flood at {where}, saying the recount was faulty and its original figure stands."),
            ]
            keep, drop = (_fmt_n(n1),), (_fmt_n(n2),)
        elif kind == "cancelled":
            rumour = rng.choice(RUMORS)
            reports = [
                (0, f"Reports of {rumour} in {place}", f"Social media users claimed that {rumour} at {where} left {_fmt_n(n1)} {noun} {verb}."),
                (0, f"{place}: {_fmt_n(n1)} {noun} said to be {verb}", f"{rng.choice(OUTLETS)} relayed claims that {_fmt_n(n1)} {noun} were {verb} by {rumour} at {where}."),
                (rng.randint(8, 25), f"{place} site visit", f"{Org} visited {where} and found no evidence of {rumour}."),
            ]
            keep, drop = (), (rumour, _fmt_n(n1))
        elif kind == "neg_waves":
            gap = rng.randint(5, 20)
            reports = [
                (0, f"{noun.capitalize()} {verb} in {place}", f"{Org} said {_fmt_n(n1)} {noun} were {verb} on the first day of the flood at {where}."),
                (0, f"Flood reaches {place}", f"{Org2} also put the number of {noun} {verb} on the first day of the flood at {where} at {_fmt_n(n1)}."),
                (gap, f"Second flood wave in {place}", f"A second wave of flooding hit {where}, and {org} said a further {_fmt_n(n2)} {noun} were {verb}."),
            ]
            keep, drop = (_fmt_n(n1), _fmt_n(n2)), ()
        else:
            gap = rng.randint(40, 75)
            reports = [
                (0, f"Fire at {place} {site}", f"{Org} said {c1} caused the fire at {where}."),
                (1, f"{place} fire under control", f"{Org2} said the fire at {where}, caused by {c1}, was under control."),
                (gap, f"New power cut at {place} {site}", f"{Org} said {c2} caused a power cut at {where}, weeks after an unrelated fire there."),
            ]
            keep, drop = (c1, c2), ()

        for k, (offset, title, body) in enumerate(reports):
            articles.append(
                Article(article_id=f"{case_id}_{k}", topic="multisource", title=title, content=body,
                        publish_date=d0 + timedelta(days=offset), source="wire")
            )
        cases.append(MultiCase(case_id, kind, keep, drop))
    articles.sort(key=lambda a: (a.publish_date, a.article_id))
    return articles, cases
