"""Corrections that really happened, taken from the T17 and Crisis news articles.

A correction case is one quantity of ONE event that the press first reported with one value and later replaced
(a recount, a revised estimate, a withdrawn figure). Both values are quoted from the articles; nothing is
written by us. Running totals ("70,000 dead since 2011") are excluded: the old value stays true for its date. So are pairs
that count different things (suspected against laboratory-confirmed deaths).
A control pairs two different events of the same kind, whose figures must both survive.

Case rule, applied to the articles only and never to a system's output: the case list was collected from
sentences that name a revision, then each value was confirmed in at least one article of its own. For every
case the stream holds, chosen by fixed rules:
  * up to 4 articles that give only the old value (the first 3 and the last one in the window);
  * up to 4 that give the new value, earliest first;
  * no old-value article from the correction onwards that only recalls the old value ("down from", "initially");
  * 6 articles of the same topic and window that mention neither.
Each article is cut to the matching sentence and its neighbours (unrelated articles: their first sentences),
because the systems summarise an article in one sentence and most of these figures sit deep in long articles.
So the text and the dates are real; the selection and the cut are ours.
"""

import gzip
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from revitls.schemas import Article

_KILL = r"(?:kill|dead|died|death|bod(?:y|ies)|massacre|toll|fatalit|casualt)"
_BPD = r",?000(?: ?(?:to|-|and) ?\d+ ?,?000)? ?(?:barrels|bpd)"


@dataclass(frozen=True)
class Value:
    """A figure: ``about`` must occur in the sentence, ``number`` is a regex for its spellings."""

    number: str
    about: str
    start: str
    end: str

    def said_in(self, text: str) -> bool:
        return bool(re.search(self.about, text, re.I)) and bool(
            re.search(rf"(?<![\w,.])(?<!\d )(?:{self.number})(?!\w|,\d|\.\d)", text, re.I)
        )


@dataclass(frozen=True)
class NaturalCase:
    """Correction: ``old`` replaced by ``new``. Control (``is_negative``): both belong to different events."""

    case_id: str
    source: str  # e.g. "crisis/syria"
    old: Value
    new: Value
    is_negative: bool = False


def _fix(cid: str, source: str, about: str, old: str, new: str, start: str, turn: str, end: str) -> NaturalCase:
    """``turn``: first day on which the new value is accepted as a report of the correction."""
    return NaturalCase(cid, source, Value(old, about, start, end), Value(new, about, turn, end))


def _two(cid: str, source: str, a: tuple[str, str, str, str], b: tuple[str, str, str, str]) -> NaturalCase:
    return NaturalCase(cid, source, Value(*a), Value(*b), True)


_RECALLS = re.compile(
    r"\b(?:initial\w*|previous\w*|earlier|first (?:said|reported|estimated)|revis\w+|scaled back|(?:down|up|declin\w+|ris\w+|rose|cut) from)\b", re.I
)
HOULA = r"(?:Houla|Hula|Homs)"
TREMSEH = r"(?:Tr[ei]+msa?eh?|Tremsa|Treimsa)"
CASES = (
    _fix("bp_leak_1", "t17/bpoil", r"leak|gush|spill|pour|pump|spew|flow", rf"1{_BPD}", rf"5{_BPD}", "2010-04-24", "2010-04-29", "2010-05-03"),
    _fix("bp_leak_2", "t17/bpoil", r"leak|gush|spill|pour|pump|spew|flow", rf"5{_BPD}", rf"1[29]{_BPD}", "2010-05-10", "2010-05-27", "2010-06-03"),
    _fix("bp_leak_3", "t17/bpoil", r"leak|gush|spill|pour|pump|spew|flow", rf"1[29]{_BPD}", rf"40{_BPD}", "2010-05-27", "2010-06-10", "2010-06-14"),
    _fix("bp_leak_4", "t17/bpoil", r"leak|gush|spill|pour|pump|spew|flow", rf"40{_BPD}", rf"(?:35|60){_BPD}", "2010-06-10", "2010-06-15", "2010-06-19"),
    _fix("bp_siphon", "t17/bpoil", r"siphon|captur|tube|collect", rf"5{_BPD}", rf"2,?200 barrels", "2010-05-20", "2010-05-21", "2010-05-25"),
    _fix("flu_mexico", "t17/h1n1", r"Mexic", r"1(?:76|68|59|52|49)", r"101", "2009-04-27", "2009-05-02", "2009-05-06"),
    _fix("syria_children", "crisis/syria", r"child", r"256", r"307", "2011-11-27", "2011-12-02", "2011-12-12"),
    _fix("houla", "crisis/syria", HOULA, r"9[02]", r"1(?:08|16)", "2012-05-25", "2012-05-27", "2012-06-02"),
    _fix("tremseh", "crisis/syria", TREMSEH + r"|activists", r"2[02]0", r"103", "2012-07-12", "2012-07-15", "2012-07-20"),
    _fix("beirut_bomb", "crisis/syria", r"Beirut|Leban", r"(?:8|eight)", r"(?:3|three) (?:dead|people|killed|deaths)", "2012-10-19", "2012-10-21", "2012-10-24"),
    _fix("syria_displaced", "crisis/syria", r"displaced", r"1\.[25]", r"2\.5", "2012-09-20", "2012-11-13", "2012-11-20"),
    _fix("banias", "crisis/syria", r"Bani?y?as", r"62", r"145", "2013-05-02", "2013-05-16", "2013-05-20"),
    _fix("sanaa_street", "crisis/yemen", _KILL, r"(?:39|41)", r"47", "2011-06-01", "2011-06-02", "2011-06-04"),
    _fix("libya_war_dead", "crisis/libya", _KILL, r"(?:30|50),?000", r"4,?700", "2011-09-05", "2013-01-08", "2013-01-20"),
    _fix("cairo_guard", "crisis/egypt", _KILL, r"(?:34|35|40|42)", r"51", "2013-07-08", "2013-07-08", "2013-07-10"),
    _two("n_damascus_dec_mar", "crisis/syria", (r"44", r"Damascus", "2011-12-23", "2011-12-27"), (r"27", r"Damascus", "2012-03-17", "2012-03-20")),
    _two("n_houla_qubair", "crisis/syria", (r"1(?:08|16)", HOULA, "2012-05-27", "2012-06-02"), (r"78", r"Qub[ae]i?r", "2012-06-06", "2012-06-14")),
    _two("n_banias_reyhanli", "crisis/syria", (r"(?:50|62|77|100)", r"Bani?y?as|Bayda", "2013-05-02", "2013-05-06"), (r"4[2-9]", r"Reyhanl", "2013-05-11", "2013-05-15")),
    _two("n_qubair_tremseh", "crisis/syria", (r"78", r"Qub[ae]i?r", "2012-06-06", "2012-06-14"), (r"2[02]0", TREMSEH, "2012-07-12", "2012-07-15")),
    _two("n_tremseh_daraya", "crisis/syria", (r"2[02]0", TREMSEH, "2012-07-12", "2012-07-15"), (r"[236][02]0", r"Dara[iy]+a", "2012-08-25", "2012-08-30")),
    _two("n_parade_academy", "crisis/yemen", (r"9\d|100", r"parade|rehearsal", "2012-05-21", "2012-05-24"), (r"(?:8|10|20|22)", r"academy|cadet", "2012-07-11", "2012-07-13")),
    _two("n_abyan_parade", "crisis/yemen", (r"1[0-9]\d|200", r"Abyan|Zinjibar", "2012-03-04", "2012-03-09"), (r"9\d|100", r"parade|rehearsal", "2012-05-21", "2012-05-24")),
    _two("n_snipers_street", "crisis/yemen", (r"4[56]|5[0-2]", r"protest", "2011-03-18", "2011-03-21"), (r"(?:39|41|47)", _KILL, "2011-06-01", "2011-06-04")),
    _two("n_copts_football", "crisis/egypt", (r"2[4-6]", r"Copt|Christian", "2011-10-09", "2011-10-13"), (r"7[0-9]", r"soccer|football|Port Said", "2012-02-01", "2012-02-05")),
    _two("n_football_abbasiya", "crisis/egypt", (r"7[0-9]", r"soccer|football|Port Said", "2012-02-01", "2012-02-05"), (r"(?:11|20)", _KILL, "2012-05-02", "2012-05-05")),
    _two("n_majer_sirte", "crisis/libya", (r"85", r"NATO|Zlitan|Majer", "2011-08-09", "2011-08-12"), (r"53", r"Sirte|bod(?:y|ies)|execut", "2011-10-23", "2011-10-27")),
)

# Named before any system was run: cases whose two figures may not measure exactly the same thing.
DOUBTFUL = {
    "libya_war_dead": "all deaths against rebel supporters only, 16 months apart",
    "syria_displaced": "a number that also grows over time",
    "cairo_guard": "the late 42 is the Brotherhood's own count",
    "beirut_bomb": "one article carries the corrected figure",
}

_TREEBANK = {"-LRB-": "(", "-RRB-": ")", "``": '"', "''": '"', "\\/": "/"}


def sentences(text: str) -> list[str]:
    for raw, plain in _TREEBANK.items():
        text = text.replace(raw, plain)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" ([.,;:!?%)])", r"\1", text).replace("( ", "(").replace("$ ", "$")
    text = re.sub(r"(\d) ,(\d{3})", r"\1,\2", text)
    return [s for s in re.split(r"(?<=[.!?])[\"”’']* +(?=[A-Z\"“'(])", text) if s.strip()]


def _cut(sents: list[str], hit: int, limit: int = 420) -> str:
    """The sentence at ``hit`` with its neighbours; an over-long neighbour (page furniture) is left out."""
    around = [sents[i] for i in (hit - 1, hit, hit + 1) if 0 <= i < len(sents) and (i == hit or len(sents[i]) <= limit)]
    return " ".join(around)


def _load(raw_root: Path, source: str) -> list[tuple[date, str, list[str]]]:
    rows = []
    with gzip.open(raw_root / source / "articles.preprocessed.jsonl.gz", "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            a = json.loads(line)
            rows.append((date.fromisoformat(str(a["time"])[:10]), f"{a.get('id')}@{n}", a.get("text") or ""))
    return sorted(rows)  # type: ignore[arg-type,return-value]


def _hit(sents: list[str], want: Value, avoid: Value | None) -> int | None:
    good = [i for i, s in enumerate(sents) if len(s) <= 600 and want.said_in(s)]
    if avoid is not None and any(avoid.said_in(s) for s in sents):
        return None
    return good[0] if good else None


def build_natural_suite(
    raw_root: str | Path = "data/raw", sources: tuple[str, ...] | None = None, cases: tuple[NaturalCase, ...] | None = None
) -> tuple[dict[str, list[Article]], list[NaturalCase]]:
    """Return one article stream per case. Deterministic; needs only the raw article files."""
    root = Path(raw_root)
    streams: dict[str, list[Article]] = {}
    chosen = [c for c in (CASES if cases is None else cases) if sources is None or c.source in sources]
    for source in dict.fromkeys(c.source for c in chosen):
        here = [c for c in chosen if c.source == source]
        spans = [(date.fromisoformat(c.old.start), date.fromisoformat(c.new.end)) for c in here]
        rows = [
            (d, i, sentences(t)) for d, i, t in _load(root, source)  # type: ignore[arg-type]
            if any(lo <= d <= hi for lo, hi in spans)
        ]
        for case in here:
            def pick(v: Value, avoid: Value | None) -> list[tuple[date, str, str]]:
                found, seen = [], set()
                for d, i, s in rows:
                    if date.fromisoformat(v.start) <= d <= date.fromisoformat(v.end):
                        k = _hit(s, v, None if case.is_negative else avoid)
                        if k is not None and case.is_negative and avoid and avoid.said_in(_cut(s, k)):
                            continue  # an article may recall the other event, but not in the part we show
                        if k is not None and (key := s[k][:80]) not in seen:  # one copy of a syndicated report
                            seen.add(key)
                            found.append((d, i, _cut(s, k)))
                return found

            old = pick(case.old, case.new)
            if not case.is_negative:
                old = [x for x in old if x[0] < date.fromisoformat(case.new.start) or not _RECALLS.search(x[2])]
            old = old[:3] + old[3:][-1:]
            new = [x for x in pick(case.new, case.old if case.is_negative else None) if x[1] not in {o[1] for o in old}][:4]
            used = {i for _, i, _ in old + new}
            start, end = date.fromisoformat(case.old.start), date.fromisoformat(case.new.end)
            rest = [
                (d, i, " ".join(s[:3])) for d, i, s in rows
                if start <= d <= end and i not in used and 60 <= len(" ".join(s[:3])) <= 900
                and not any(v.said_in(x) for v in (case.old, case.new) for x in s)
            ]
            other = [rest[(2 * k + 1) * len(rest) // 12] for k in range(6)] if len(rest) >= 6 else rest
            tag = [("old", x) for x in old] + [("new", x) for x in new] + [("bg", x) for x in other]
            streams[case.case_id] = [
                Article(article_id=f"{case.case_id}_{kind}_{n}", topic=source.split("/")[1], title=text[:90].rsplit(" ", 1)[0],
                        content=text, publish_date=d)
                for n, (kind, (d, _i, text)) in enumerate(sorted(tag, key=lambda x: x[1][:2]))
            ]
    return streams, chosen


def score_natural(entries: list[str], case: NaturalCase) -> dict[str, bool]:
    """``entries``: the texts of a system's timeline."""
    has_old = [t for t in entries if case.old.said_in(t)]
    has_new = [t for t in entries if case.new.said_in(t)]
    if case.is_negative:
        return {"ok": bool(has_old) and bool(has_new), "new_present": bool(has_new), "old_left": bool(has_old)}
    left = [t for t in has_old if t not in has_new]  # "raised from 92 to 116" states the correction
    return {"ok": bool(has_new) and not left, "new_present": bool(has_new), "old_left": bool(left)}
