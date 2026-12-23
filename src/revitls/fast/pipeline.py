"""ReviTLS-Fast: pick days and sentences without a model, then check only what the timeline will show.

1. Selection (no model): the most-mentioned days and the most central sentences of each.
2. Conflict graph (no model): link each selected sentence to reports that deny it, or give another figure,
   cause or date for it. Links use word overlap, so no embedding model is needed.
3. Reading (model): one call per conflict group, within a budget proportional to the number of articles.
4. Decision (Z3) and guarded repair, shared with the full system (``revitls.graph``).
"""

import math
import re
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from typing import Any

from revitls.config import ReviTLSConfig
from revitls.fast.dates import explicit_dates, resolve_dates
from revitls.fast.select import DatedSentence, build_pools, document_frequency, rank_days, rank_sentences, split_sentences, words
from revitls.graph.builder import (
    _CORRECTION, _NEWS_CORRECTION, ClaimNode, Component, ConflictEdge, cause_tokens, components, denies_occurrence, jaccard,
)
from revitls.graph.reconciler import ClaimGraphReconciler, mentions
from revitls.graph.solver import Method
from revitls.pipeline.cues import has_measure_conflict
from revitls.pipeline.state_manager import EventStateManager
from revitls.schemas import Article, EventState, EventStatus, ExtractedEvent, TimelineEntry


# Nouns after a number that measure nothing an event report would correct: clock times, zones, durations.
_NOT_A_MEASURE = re.compile(
    r"(\d[\d,.:]*) ?(?=(?:am|pm|a\.m|p\.m|bst|gmt|edt|est|et|utc|cents?|percent|seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"times?|updated|last|now|of|in|to|at|on|by|or|as|after|when|who)\b)", re.IGNORECASE)
# "is due to visit" is a plan, not a cause.
_DUE_TO_BE = re.compile(
    r"\bdue to (?=(?:be|have|take|meet|start|begin|end|visit|arrive|appear|announce|report|make|give|speak|address|hold|go|leave|"
    r"return|open|close|vote|travel|attend|join|release|run|play|face|sign|expire|discuss|present|reach|fly|testify|become)\b)", re.IGNORECASE)
# "HOUSTON | Thu Jun 10, 2010 7:51 pm EDT HOUSTON (Reuters) - ": page furniture, not a claim about a day or a figure.
_TIMESTAMP = re.compile(r"^.{0,90}?\b(?:19|20)\d\d ?,? \d{1,2}[:.]\d\d ?(?:[ap]m)? ?(?:E[DS]?T|BST|GMT)\b", re.IGNORECASE)
_AGENCY = re.compile(r"^.{0,60}?(?:\(|-LRB- ?)(?:Reuters|AP|AFP|CNN)(?:\)| ?-RRB-) ?-+")
_COMMENT = re.compile(r"\d{1,2}:\d\d ?[ap]m ?\||\| ?Reply\b", re.IGNORECASE)  # reader comments under web articles


def _figures(text: str) -> str:
    return _NOT_A_MEASURE.sub("", text)


def _body(text: str) -> str:
    return _AGENCY.sub("", _TIMESTAMP.sub("", text))


def _causes(text: str) -> set[str]:
    return cause_tokens(_DUE_TO_BE.sub("", text))


# Imaginary documents without the word: keeps the shared words of a five-article stream from weighing nothing.
_PRIOR_DOCS = 200


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(x * b[w] for w, x in a.items() if w in b)


@dataclass
class _Unit:
    """A sentence that may take part in a conflict."""

    article: Article
    position: int
    text: str
    day: date
    cued: bool  # correction wording in it, next to it, or in the title above it
    corrects: bool  # correction wording in the sentence itself
    vector: dict[str, float]

    @property
    def key(self) -> str:
        return f"{self.article.article_id}@{self.position}@{self.day}"


class FastReviTLS:
    def __init__(self, cfg: ReviTLSConfig, llm_7b: Any, llm_14b: Any, use_graph: bool = True) -> None:
        self.cfg, self.use_graph = cfg, use_graph
        self.state_mgr = EventStateManager()
        self.graph = ClaimGraphReconciler(cfg.graph, llm_14b if cfg.fast.reader == "verifier" else llm_7b, None, self.state_mgr)
        self.last_diagnostics: dict[str, Any] = {}

    def run_stream(self, articles: list[Article], num_dates: int = 20) -> tuple[list[TimelineEntry], list[EventState]]:
        self.prepare(articles, num_dates)
        return self.finish(self.cfg.graph.resolver if self.use_graph else None)

    # -- steps 1 and 2 ------------------------------------------------------------------------------------------

    def prepare(self, articles: list[Article], num_dates: int) -> None:
        t0 = time.perf_counter()
        self.graph.readings.clear()
        ordered = sorted(articles, key=lambda a: (a.publish_date, a.article_id))
        pools = build_pools(ordered)
        self._df, self._n_docs = document_frequency(ordered)
        self.visible: list[_Unit] = []
        self._votes: dict[str, int] = {}
        # Short streams, where every day is shown, keep the sentence choice the conflict links were developed on.
        lead = self.cfg.fast.lead_weight if len(pools) > num_dates else 0.0
        for day in rank_days(pools, self.cfg.fast.day_score)[:num_dates]:
            chosen: list[_Unit] = []
            for s in rank_sentences(pools[day], self._df, self._n_docs, lead=lead):
                unit = self._unit(s, day)
                if all(_cosine(unit.vector, c.vector) < self.cfg.fast.copy_sim for c in chosen):
                    chosen.append(unit)
                if len(chosen) == self.cfg.fast.sentences_per_day:
                    break
            for unit in chosen:
                self.visible.append(unit)
                self._votes[unit.key] = pools[day].votes
        t1 = time.perf_counter()
        self.nodes: list[ClaimNode] = []
        self.groups: list[Component] = []
        self._found = Counter[str]()
        if self.use_graph:
            self._link(ordered)
        else:
            self.nodes, self._home = self._nodes(self.visible), {}
        self.diag = {"select_s": round(t1 - t0, 3), "link_s": round(time.perf_counter() - t1, 3), "n_articles": len(ordered)}

    def _vector(self, text: str) -> dict[str, float]:
        v = {
            w: (1 + math.log(c)) * math.log((self._n_docs + _PRIOR_DOCS) / (self._df[w] + 2))
            for w, c in Counter(words(text)).items() if not w[0].isdigit()
        }
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def _unit(self, s: DatedSentence, day: date) -> _Unit:
        sents = split_sentences(s.article.content) or [s.article.title]
        around = " ".join(sents[max(0, s.position - 1): s.position + 2]) + (f" {s.article.title}" if s.position == 0 else "")
        low = around.lower()
        return _Unit(s.article, s.position, s.text, day, bool(_CORRECTION.search(low) or _NEWS_CORRECTION.search(low)),
                     bool(_CORRECTION.search(s.text.lower())), self._vector(s.text))

    def _units(self, articles: list[Article]) -> list[_Unit]:
        """Every sentence that carries a figure, a cause, a denial or correction wording."""
        out = []
        for a in articles:
            for i, text in enumerate(split_sentences(a.content) or [a.title]):
                if _COMMENT.search(text):
                    continue
                low = text.lower()
                if any(ch.isdigit() for ch in text) or _CORRECTION.search(low) or cause_tokens(text) or denies_occurrence(text):
                    days = resolve_dates(text, a.publish_date)
                    out.append(self._unit(DatedSentence(a, i, text, bool(days)), days[0] if days else a.publish_date))
        return out

    def _nodes(self, units: list[_Unit]) -> list[ClaimNode]:
        units = sorted(units, key=lambda u: (u.article.publish_date, u.article.article_id, u.position, u.day))
        return [
            ClaimNode(i, u.article.model_copy(update={"article_id": u.key}), ExtractedEvent(
                source_article_id=u.key, publish_date=u.article.publish_date, event_date=u.day, summary=u.text))
            for i, u in enumerate(units)
        ]

    def _conflict(self, old: _Unit, new: _Unit, sim: float) -> str | None:
        """Type of the conflict between an earlier and a later report, if any."""
        old_text, new_text = _body(old.text), _body(new.text)
        differs = has_measure_conflict(_figures(new_text), _figures(old_text))
        if new.cued and differs:
            return "count"
        if sim < self.cfg.fast.link_sim:
            return None
        strong = sim >= self.cfg.fast.strong_sim
        if strong and denies_occurrence(old.text) != denies_occurrence(new.text):
            return "denial"
        a, b = _causes(old.text), _causes(new.text)
        if a and b and jaccard(a, b) < self.cfg.graph.same_text_jaccard:
            return "cause"
        if (strong or abs((new.day - old.day).days) <= 1) and differs:
            return "count"
        x, y = explicit_dates(old_text, old.article.publish_date), explicit_dates(new_text, new.article.publish_date)
        if x and y and not x & y and min(abs((p - q).days) for p in x for q in y) <= 7:
            # Reports of neighbouring days differ in date anyway; a correction is written after the fact.
            if new.cued or (strong and (new.article.publish_date - new.day).days > 7):
                return "date"
        return "correction" if strong and new.corrects else None

    def _file_copies(self, pool: dict[str, _Unit]) -> dict[str, str]:
        """Key of the first report each sentence repeats, so that a repeated claim stands or falls as one."""
        home: dict[str, str] = {}
        firsts: list[_Unit] = []
        for n in self.nodes:
            u = pool[n.article.article_id]
            same = next((
                f for f in firsts
                if abs((f.day - u.day).days) <= 1 and _cosine(f.vector, u.vector) >= self.cfg.fast.copy_sim
                and not has_measure_conflict(f.text, u.text) and denies_occurrence(f.text) == denies_occurrence(u.text)
                and not cause_tokens(f.text) ^ cause_tokens(u.text)
            ), None)
            if same is None:
                firsts.append(u)
            home[u.key] = (same or u).key
        return home

    def _link(self, articles: list[Article]) -> None:
        fast, window = self.cfg.fast, self.cfg.graph.window_days
        pool = {u.key: u for u in [*self._units(articles), *self.visible]}
        units = list(pool.values())
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, u in enumerate(units):
            for w, x in u.vector.items():
                postings[w].append((i, x))
        order = {u.key: (u.article.publish_date, u.article.article_id, u.position) for u in units}
        links: list[tuple[str, str, str, float, bool]] = []
        for v in self.visible:
            if _COMMENT.search(v.text):
                continue
            sims: dict[int, float] = defaultdict(float)
            for w, x in v.vector.items():
                for i, y in postings[w]:
                    sims[i] += x * y
            kept = 0
            for i, sim in sorted(sims.items(), key=lambda t: (-t[1], t[0])):
                if sim < fast.figure_sim or kept >= fast.links_per_sentence:
                    break
                u = units[i]
                if u.article.article_id == v.article.article_id or abs((u.day - v.day).days) > window:
                    continue
                old, new = (v, u) if order[v.key] < order[u.key] else (u, v)
                # If the shown sentence is the newer one, only an earlier correction can make it wrong.
                if new is v and not old.cued and old.key not in self._votes:
                    continue
                kind = self._conflict(old, new, sim)
                if kind:
                    links.append((old.key, new.key, kind, sim, new.cued and kind != "correction"))
                    self._found[kind] += 1
                    kept += 1
        used = {k for link in links for k in link[:2]} | set(self._votes)
        self.nodes = self._nodes([pool[k] for k in used])
        self._pool = [pool[n.article.article_id] for n in self.nodes]
        self._home = self._file_copies(pool)
        index = {n.article.article_id: n.idx for n in self.nodes}
        edges = {ConflictEdge(index[a], index[b], kind, sim) for a, b, kind, sim, _ in links}
        groups = components(self.nodes, sorted(edges, key=lambda e: (e.a, e.b, e.kind)), self._home, self.cfg.graph)
        cued = {index[k] for a, b, _, _, c in links if c for k in (a, b)}

        def priority(g: Component) -> tuple[bool, int, int]:
            return any(i in cued for i in g.nodes), max(self._votes.get(self.nodes[i].article.article_id, 0) for i in g.nodes), -min(g.nodes)

        self._n_groups = len(groups)
        self.groups = sorted(groups, key=priority, reverse=True)[: max(1, len(articles) // fast.articles_per_read)]

    def _drop_repeats(self, by_id: dict[str, EventState]) -> int:
        """Remove shown sentences that repeat a figure the solver rejected but that were not in the group it solved."""
        unit = {u.key: u for u in self._pool}
        dropped = 0
        for cid, s in list(by_id.items()):
            shown = [unit[a] for a in s.supporting_article_ids if a in self._votes]
            if not shown or s.status != EventStatus.ACTIVE:
                continue
            for old, new, source in self.graph.outdated:
                if (mentions(s.canonical_summary, old) and not mentions(s.canonical_summary, new)
                        and max(_cosine(u.vector, unit[source].vector) for u in shown) >= self.cfg.fast.link_sim):
                    del by_id[cid]
                    dropped += 1
                    break
        return dropped

    # -- steps 3 and 4 ------------------------------------------------------------------------------------------

    def finish(self, resolver: Method | None) -> tuple[list[TimelineEntry], list[EventState]]:
        """Timeline for one resolver (None: no graph). Model readings are shared between calls."""
        t0 = time.perf_counter()
        by_id: dict[str, EventState] = {}
        state_of: dict[str, str] = {}
        for n in self.nodes:
            key = n.article.article_id
            cid = f"fast_{self._home.get(key, key)}"
            if cid in by_id:
                by_id[cid].supporting_article_ids.append(key)
                by_id[cid].corroboration_count += 1
            else:
                by_id[cid] = self.state_mgr.create_state(cid, n.article.topic, n.claim)
            state_of[key] = cid
        diag: dict[str, Any] = defaultdict(int)
        if resolver:
            self.graph.settle(self.groups, self.nodes, by_id, state_of, resolver, diag)
            diag |= {"groups_found": self._n_groups, **{f"edges_{k}": n for k, n in self._found.items()}}
            diag["repeats_dropped"] = self._drop_repeats(by_id)
        diag["seconds"] = round(time.perf_counter() - t0, 3)
        shown = [s for s in by_id.values() if any(a in self._votes for a in s.supporting_article_ids)]
        rank = {u.key: i for i, u in enumerate(self.visible)}
        shown.sort(key=lambda s: min(rank.get(a, len(rank)) for a in s.supporting_article_ids))
        days: dict[date, list[EventState]] = defaultdict(list)
        for s in shown:
            if s.status != EventStatus.RETRACTED and s.event_date:
                days[s.event_date].append(s)
        timeline = [
            TimelineEntry(event_date=d, summary=" ".join(dict.fromkeys(s.canonical_summary for s in ss)),
                          status=EventStatus.REVISED if any(s.status == EventStatus.REVISED for s in ss) else EventStatus.ACTIVE,
                          supporting_article_ids=[a for s in ss for a in s.supporting_article_ids])
            for d, ss in sorted(days.items())
        ]
        self.last_diagnostics = {**self.diag, "graph": dict(diag)}
        return timeline, deepcopy(shown)
