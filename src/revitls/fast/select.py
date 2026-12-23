"""Pick the days and the sentence of each day without a model.

A day's weight is the number of articles that name it (an article naming no day votes for its publication day).
Counting date mentions is the idea behind DATEWISE-style selection; it is not a contribution of ReviTLS.
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from revitls.fast.dates import resolve_dates
from revitls.schemas import Article

_SENT = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]*[A-Z0-9])|\n+")
_WORD = re.compile(r"[a-z][a-z'-]{2,}|\d[\d,.]*\d|\d")
_STOP = frozenset(
    "the and for that with was were are has have had his her its their they this from said says but not who which will would "
    "been after more than about into over also when where what there could one two out all other some she him them can may".split()
)


@dataclass
class DatedSentence:
    article: Article
    position: int
    text: str
    named: bool  # the sentence itself names the day


@dataclass
class DayPool:
    day: date
    votes: int = 0  # articles that name the day
    recalls: int = 0  # of these, articles published more than a week later
    sentences: list[DatedSentence] = field(default_factory=list)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and len(s.strip()) > 20]


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def build_pools(articles: list[Article]) -> dict[date, DayPool]:
    """Every day inside the collection's publication span, with the sentences that report on it."""
    if not articles:
        return {}
    first, last = min(a.publish_date for a in articles), max(a.publish_date for a in articles)
    pools: dict[date, DayPool] = {}

    def pool(day: date) -> DayPool:
        return pools.setdefault(day, DayPool(day))

    for a in articles:
        voted: set[date] = set()
        sents = split_sentences(a.content) or [a.title]
        for i, s in enumerate(sents):
            for day in resolve_dates(s, a.publish_date):
                if first <= day <= last:
                    pool(day).sentences.append(DatedSentence(a, i, s, True))
                    voted.add(day)
        if not voted:
            voted.add(a.publish_date)
            pool(a.publish_date).sentences.extend(DatedSentence(a, i, s, False) for i, s in enumerate(sents[:3]))
        for day in voted:
            pool(day).votes += 1
            pool(day).recalls += (a.publish_date - day).days > 7
    return pools


def rank_days(pools: dict[date, DayPool], score: Literal["votes", "burst"] = "votes") -> list[date]:
    """``burst``: a day that later news still recalls, and that stands out from the two weeks around it, comes first.

    In a long collection the plain count spends most of the timeline on neighbouring days of one busy period.
    """
    if score == "votes":
        return sorted(pools, key=lambda d: (-pools[d].votes, d))

    def burst(day: date) -> float:
        around = sum(p.votes for k in range(-7, 8) if k and (p := pools.get(day + timedelta(days=k)))) / 14
        return (pools[day].votes + pools[day].recalls) / math.sqrt(1 + around)

    return sorted(pools, key=lambda d: (-burst(d), d))


def document_frequency(articles: list[Article]) -> tuple[Counter[str], int]:
    df: Counter[str] = Counter()
    for a in articles:
        df.update(set(words(a.content)))
    return df, len(articles)


def rank_sentences(pool: DayPool, df: Counter[str], n_docs: int, max_words: int = 60, lead: float = 0.0) -> list[DatedSentence]:
    """Sentences of a day by similarity to what all its reports have in common; ``lead`` favours the top of an article."""
    vecs: list[dict[str, float]] = []
    centroid: dict[str, float] = defaultdict(float)
    for s in pool.sentences:
        tf = Counter(words(s.text))
        v = {w: (1 + math.log(c)) * math.log((n_docs + 1) / (df[w] + 0.5)) for w, c in tf.items() if df[w] < n_docs}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        v = {w: x / norm for w, x in v.items()}
        vecs.append(v)
        for w, x in v.items():
            centroid[w] += x

    def score(i: int) -> tuple[float, int]:
        n = len(pool.sentences[i].text.split())
        fit = (1.0 if 8 <= n <= max_words else 0.5) / (1 + lead * pool.sentences[i].position)
        return fit * sum(x * centroid[w] for w, x in vecs[i].items()), -pool.sentences[i].position

    return [pool.sentences[i] for i in sorted(range(len(vecs)), key=score, reverse=True)]
