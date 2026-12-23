"""Claim graph: nodes are extracted claims, edges are typed conflicts found without a model call.

A conflict edge joins two similar claims within the date window when
  denial  one says the event did not happen and the other does not;
  cause   both name a cause, in differently worded cause sentences;
  count   the same measure has different numbers for the same day, or the later claim is worded as a correction;
  correction  the later claim is worded as a correction or withdrawal (it need not restate a value);
  echo    (news_links only) a similar report repeats a number that another edge already disputes.
Edges only decide which small groups of claims the verifier model reads; they never change a state.
"""

import re
from dataclasses import dataclass, field

import numpy as np

from revitls.config import GraphConfig
from revitls.pipeline.cues import has_measure_conflict, measure_values
from revitls.schemas import Article, ExtractedEvent

_UNCONFIRMED = re.compile(
    r"\b(?:no|not|never|without)\b(?:\s+\w+){0,3}\s+(?:confirm\w*|verif\w*|specif\w*|provide\w*|details?|clear)\b"
)
_NON_OCCURRENCE = re.compile(
    r"\b(?:no (?:evidence|sign|trace|indication)s? of|(?:did|had|has) (?:not|never) (?:\w+ )?(?:occur|happen|take place|taken place)\w*"
    r"|did not find (?:any )?(?:evidence|sign|trace)|never (?:occurred|happened|took place)"
    r"|(?:there (?:was|were|had been|has been) no|no) (?:\w+[ -]){1,6}?(?:at|in|near|on|occurred|happened|took place|had occurred)"
    r"|(?:nothing|none)\b[^.]{0,60}\b(?:occurred|happened|took place)|no such"
    r"|false (?:alarm|report|rumou?r|claim)s?|reports? (?:were|was) (?:false|untrue|wrong)|debunk\w*|hoax|unfounded)\b"
)
_NEGATION = re.compile(r"\b(?:no|not|never|nothing|none|neither|false|untrue|wrong|hoax|unfounded|debunk\w*|fabricat\w*)\b|n't\b")
# Wider than the frozen Phase 1 lexicon, which must not change: v3 also needs corrections of corrections.
_CORRECTION = re.compile(
    r"\b(?:correct(?:s|ed|ing|ion|ions)|revis(?:e|es|ed|ing|ion|ions)|withdr[ae]w\w*|retract\w*|amend\w*|recount\w*|"
    r"clarif\w*|debunk\w*|supersed\w*|rul(?:e|ed|es|ing) out|earlier (?:figure|count|report|statement|explanation|estimate)s?|"
    r"previously (?:reported|stated|estimated|announced))\b"
)
_NEWS_CORRECTION = re.compile(
    r"\b(?:(?:previous|prior|initial|original|last|first|earlier|official)(?:ly)? (?:\w+ )?(?:estimate|figure|toll|tally|count|report|number)s?"
    r"|(?:up|down|increase|jump) (?:from|on) (?:\w+ ){0,3}(?:estimate|figure|toll|tally|\d)"
    r"|(?:rais|lower|cut|doubl|tripl|updat|scal|increas|reduc)\w*(?: back)? (?:\w+ ){0,3}(?:estimate|figure|toll|tally|count)s?"
    r"|than (?:\w+ ){0,2}(?:thought|estimated|reported|announced))\b"
)
_CAUSE = re.compile(
    r"\b(?:caus(?:e|ed|es|ing)|blam(?:e|ed|es|ing)|attribut\w+ to|due to|because of|triggered by|result(?:ed)? (?:of|from)|"
    r"responsible for|traced to)\b"
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9][a-z0-9\-']*")
_STOP = set(
    "the and that this with from were was are has had have been its their his her for but not after before initially "
    "initial early earlier later report reports reported said says stated according which into over also than then".split()
)


def content_tokens(text: str) -> set[str]:
    """Lower-case content words and separator-free numbers."""
    low = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    return {t for t in _WORD.findall(low) if t not in _STOP and (len(t) >= 3 or t.isdigit())}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def denies_occurrence(text: str) -> bool:
    """True for "found no evidence of a breach", False for "no official confirmation was provided"."""
    return bool(_NON_OCCURRENCE.search(_UNCONFIRMED.sub(" ", text.lower())))


def is_negated(text: str) -> bool:
    """Looser test for a quote the model already labelled as a denial: any negation beyond "not confirmed"."""
    return bool(_NEGATION.search(_UNCONFIRMED.sub(" ", text.lower())))


def cause_tokens(text: str) -> set[str]:
    """Content words of the sentences that name a cause; empty if there are none."""
    return {t for s in _SENTENCE.split(text) if _CAUSE.search(s.lower()) for t in content_tokens(s)}


@dataclass(frozen=True)
class ClaimNode:
    idx: int
    article: Article
    claim: ExtractedEvent

    @property
    def text(self) -> str:
        return f"{self.article.title}. {self.claim.summary}"


@dataclass(frozen=True)
class ConflictEdge:
    a: int
    b: int
    kind: str
    sim: float


@dataclass
class Component:
    nodes: list[int]
    kinds: set[str] = field(default_factory=set)


def conflict_edges(
    nodes: list[ClaimNode], vectors: np.ndarray, cfg: GraphConfig, near_misses: list[tuple[float, int, int, str]] | None = None
) -> list[ConflictEdge]:
    """Typed conflict edges between similar claims. ``nodes`` must be in publication order.

    ``near_misses`` collects conflicts up to 0.15 below the similarity threshold, to judge that threshold.
    """
    floor = cfg.sim - 0.15 if near_misses is not None else cfg.sim
    denies = [denies_occurrence(n.text) for n in nodes]
    causes = [cause_tokens(n.text) for n in nodes]
    cued = [
        bool(_CORRECTION.search(n.text.lower()) or (cfg.news_links and _NEWS_CORRECTION.search(n.text.lower()))) for n in nodes
    ]
    entities = [content_tokens(" ".join(n.claim.entities)) for n in nodes]
    days = np.array([(n.claim.event_date or n.claim.publish_date).toordinal() for n in nodes])
    edges: list[ConflictEdge] = []
    for j in range(1, len(nodes)):
        sims = vectors[:j] @ vectors[j]
        near = np.flatnonzero((sims >= floor) & (np.abs(days[:j] - days[j]) <= cfg.window_days))
        corrected = 0
        for i in near[np.argsort(-sims[near], kind="stable")]:
            i = int(i)
            if entities[i] and entities[j] and not entities[i] & entities[j]:
                continue
            if denies[i] != denies[j]:
                kind = "denial"
            elif causes[i] and causes[j] and jaccard(causes[i], causes[j]) < cfg.same_text_jaccard:
                kind = "cause"
            elif (abs(int(days[i] - days[j])) <= 1 or cued[j]) and has_measure_conflict(nodes[j].text, nodes[i].text):
                kind = "count"
            elif cued[j] and corrected < cfg.correction_links and sims[i] >= cfg.sim:
                kind = "correction"
                corrected += 1
            else:
                continue
            if sims[i] < cfg.sim:
                near_misses.append((round(float(sims[i]), 3), i, j, kind))  # type: ignore[union-attr]
                continue
            edges.append(ConflictEdge(i, j, kind, float(sims[i])))
    if cfg.news_links:
        edges += _echo_edges(nodes, vectors, cfg, edges, days, entities)
    return edges


def _echo_edges(
    nodes: list[ClaimNode], vectors: np.ndarray, cfg: GraphConfig, edges: list[ConflictEdge], days: np.ndarray, entities: list[set[str]]
) -> list[ConflictEdge]:
    """Link each report that repeats a disputed number to the disputed claim it agrees with."""
    values = [measure_values(n.text) for n in nodes]
    disputed: dict[int, set[tuple[str, str]]] = {}
    for e in edges:
        if e.kind not in ("count", "correction"):
            continue
        for x, y in ((e.a, e.b), (e.b, e.a)):
            disputed.setdefault(x, set()).update(
                (noun, v) for noun, vs in values[x].items() for v in vs - values[y].get(noun, set())
                if e.kind == "correction" or noun in values[y]
            )
    linked = {frozenset((e.a, e.b)) for e in edges}
    out: list[ConflictEdge] = []
    for x, pairs in disputed.items():
        sims = vectors @ vectors[x]
        for k in np.flatnonzero((sims >= cfg.sim) & (np.abs(days - days[x]) <= cfg.window_days)):
            k = int(k)
            key = frozenset((x, k))
            if len(key) < 2 or key in linked or (entities[k] and entities[x] and not entities[k] & entities[x]):
                continue
            if any(v in values[k].get(noun, ()) for noun, v in pairs):
                linked.add(key)
                out.append(ConflictEdge(min(x, k), max(x, k), "echo", float(sims[k])))
    return out


def components(
    nodes: list[ClaimNode], edges: list[ConflictEdge], state_of: dict[str, str], cfg: GraphConfig
) -> list[Component]:
    """Group conflicting claims, strongest edge first, never beyond ``max_claims`` per group.

    Claims already filed under the same event state join their group while there is room, so the
    solver sees how widely a value is supported.
    """
    parent = list(range(len(nodes)))
    size = [1] * len(nodes)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] + size[rb] > cfg.max_claims:
                return False
            parent[rb] = ra
            size[ra] += size[rb]
        return True

    kinds: dict[int, set[str]] = {}
    for e in sorted(edges, key=lambda e: (e.kind == "echo", -e.sim, e.a, e.b)):
        if union(e.a, e.b):
            kinds.setdefault(e.a, set()).add(e.kind)
    in_conflict = {x for e in edges for x in (e.a, e.b)}
    first_of_state: dict[str, int] = {}
    for x in sorted(in_conflict):
        first_of_state.setdefault(state_of.get(nodes[x].article.article_id, ""), x)
    first_of_state.pop("", None)
    for n in nodes:
        anchor = first_of_state.get(state_of.get(n.article.article_id, ""))
        if anchor is not None and n.idx not in in_conflict:
            union(anchor, n.idx)
    groups: dict[int, Component] = {}
    for n in nodes:
        groups.setdefault(find(n.idx), Component([])).nodes.append(n.idx)
    for x, ks in kinds.items():
        groups[find(x)].kinds |= ks
    return [g for g in groups.values() if g.kinds]
