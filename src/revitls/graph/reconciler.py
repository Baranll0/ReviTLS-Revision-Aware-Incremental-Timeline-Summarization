"""Phase 3: read each conflicting claim group once with the verifier model, solve it, update the states.

The model only transcribes what each report asserts; it is never asked which report is right. The
solver decides that, and deterministic guards check every change against the source text:
  * a value counts only if its words occur in the report it is attributed to;
  * an event is retracted only with a verbatim non-occurrence quote from the denying report;
  * a state is rewritten only if the new sentence carries the accepted value and no rejected one.
"""

import re
import time
from collections import defaultdict
from datetime import date
from typing import Any

import numpy as np

from revitls.config import GraphConfig
from revitls.fast.dates import explicit_dates, resolve_dates
from revitls.graph.builder import (
    _CORRECTION,
    _SENTENCE,
    ClaimNode,
    Component,
    components,
    conflict_edges,
    content_tokens,
    denies_occurrence,
    is_negated,
    jaccard,
)
from revitls.graph.solver import FALSE, OCCURRED, Method, Solution, SolverClaim, Weights, solve
from revitls.pipeline.state_manager import _purge_stale_clauses
from revitls.schemas import Article, EventState, EventStatus, ExtractedEvent, RevisionAction, RevisionRecord

READER_SYSTEM_PROMPT = (
    "You transcribe what news reports assert, so that a separate program can compare them. "
    "Do not decide which report is right and do not use outside knowledge. Return valid JSON only."
)
DATE = "date"
_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_RANGE = re.compile(r"\d[\d,.]*[^\d.;]{0,20}?(?:-|\u2013|\bto\b|\band\b)\s*\d")
CERTAINTIES = ("unconfirmed", "reported", "official")


def relevant_excerpt(text: str, claim: str, limit: int = 500) -> str:
    """The sentences of ``text`` closest to ``claim``, in reading order, up to ``limit`` characters.

    In real articles the disputed figure or the correction usually lies far below the opening paragraph.
    """
    if len(text) <= limit:
        return text
    want = content_tokens(claim)
    sents = _SENTENCE.split(text)

    def score(i: int) -> float:
        toks = content_tokens(sents[i])
        shared = toks & want
        numbers = sum(any(ch.isdigit() for ch in t) for t in shared)
        return len(shared) + 2 * numbers + (1.5 if shared and _CORRECTION.search(sents[i].lower()) else 0)

    chosen: list[int] = []
    room = limit
    for i in sorted(range(len(sents)), key=lambda i: (-score(i), i)):
        if score(i) <= 0:
            break
        if len(sents[i]) + 1 <= room:
            chosen.append(i)
            room -= len(sents[i]) + 1
    return " ".join(sents[i] for i in sorted(chosen)) or text[:limit]


def _reader_prompt(nodes: list[ClaimNode], excerpt: str = "head", dates: bool = False) -> str:
    def shown(n: ClaimNode) -> str:
        return relevant_excerpt(n.article.content, n.claim.summary) if excerpt == "relevant" else n.article.content[:500]

    block = "\n".join(
        f"[{i}] published {n.article.publish_date}: {n.article.title}. {shown(n)}"
        for i, n in enumerate(nodes)
    )
    return (
        f"Reports, oldest first:\n{block}\n\n"
        "Most of these describe one incident. For EVERY report return an object with:\n"
        "- id: the report number\n"
        "- same_incident: false if it is about a different incident than the majority\n"
        "- occurred: true if it treats the incident as real or alleged, false ONLY if it says the incident itself "
        "never happened or that no evidence of it was found. Denying a side allegation, a remark or a cause is NOT false.\n"
        "- quote: if occurred is false, the exact words from the report that say so, else null\n"
        "- cause: the cause this report itself now gives, copied word for word, else null. Never list a cause it rules out.\n"
        "- counts: object of measured noun -> number this report itself now gives, e.g. {\"injured workers\": \"120\"}; "
        "use the same noun for the same measure in every report; omit numbers it withdraws\n"
        + ("- date: YYYY-MM-DD if this report itself now gives the day the incident took place, else null\n" if dates else "")
        +
        "- certainty: unconfirmed (rumour, social media, early speculation), reported (attributed or relayed), or official "
        "(a named authority, investigation or final report states it)\n"
        "- corrects: list of ids of earlier reports that this report explicitly corrects, denies, retracts or withdraws, else []\n"
        "- statement: one sentence with what this report says is true now, without mentioning any replaced or ruled-out value\n"
        "Return JSON: {\"reports\": [ ... ]}."
    )


def _iso(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def mentions(text: str, value: str) -> bool:
    """All content words of ``value`` occur in ``text`` (numbers compared without separators)."""
    want = content_tokens(value)
    return bool(want) and want <= content_tokens(text)


def _figure(raw: Any) -> str:
    """The figure in a transcribed count, "" if there is none or more than one.

    "5,000 barrels (210,000 gallons)" is 5000, the bracket being a conversion; "12,000 to 19,000 barrels" is the
    range "12000 19000", which a text states only if it holds both ends.
    """
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(raw))
    m = _RANGE.search(text)
    numbers = [n.replace(",", "") for n in _NUMBER.findall(text)]
    if m and len(numbers) == 2:
        return " ".join(numbers)
    return numbers[0] if len(numbers) == 1 else ""


def _is_addition(text: str, figure: str) -> bool:
    """``text`` gives the figure only as an addition ("a further 7,429 people", "12 more bodies"), not as a new total."""
    plain = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    given = len(re.findall(rf"(?<![\d.]){re.escape(figure)}(?![\d]|\.\d)", plain))
    added = len(re.findall(rf"\b(?:further|another|additional|extra) {re.escape(figure)}\b|(?<![\d.]){re.escape(figure)} more\b", plain, re.I))
    return added > 0 and added == given


def _quoted_denial(quote: str, source: str) -> bool:
    """The quote is verbatim, negated, and the source sentence around it denies that the event happened."""
    q, text = _norm_ws(quote), _norm_ws(source)
    at = text.find(q) if q else -1
    if at < 0 or not is_negated(q):
        return False
    start = max(text.rfind(mark, 0, at) for mark in (". ", "! ", "? ")) + 1
    ends = [e for e in (text.find(mark, at + len(q) - 1) for mark in (". ", "! ", "? ")) if e >= 0]
    return denies_occurrence(text[start : min(ends, default=len(text))])


def _corrected_date(states: list[EventState]) -> date | None:
    """A date that Phase 2 explicitly corrected, newest correction first."""
    found = [
        (r.timestamp, s.event_date)
        for s in states
        for r in s.revision_history
        if r.action != RevisionAction.CORROBORATE and r.previous_date and r.new_date == s.event_date and r.previous_date != r.new_date
    ]
    return max(found, key=lambda x: x[0])[1] if found else None


def _group_values(raw: list[str]) -> dict[str, str]:
    """Map each wording to one representative, so "cracked coolant line" equals "a cracked coolant line"."""
    rep: dict[str, str] = {}
    for value in raw:
        toks = content_tokens(value)
        for known in dict.fromkeys(rep.values()):
            other = content_tokens(known)
            if toks == other or (
                not any(t.isdigit() for t in toks | other) and (toks <= other or other <= toks or jaccard(toks, other) >= 0.5)
            ):
                rep[value] = known
                break
        else:
            rep[value] = value
    return rep


class ClaimGraphReconciler:
    """Builds the claim graph, reads each conflict group once, and applies the solver's decision."""

    def __init__(self, cfg: GraphConfig, llm: Any, embedder: Any, state_mgr: Any) -> None:
        self.cfg, self.llm, self.embedder, self.state_mgr = cfg, llm, embedder, state_mgr
        # (rejected figure, accepted figure, report that gave the rejected one), filled by settle()
        self.outdated: list[tuple[str, str, str]] = []
        self.readings: dict[tuple[str, ...], list[dict[str, Any]]] = {}  # reused across resolvers

    def reconcile(
        self,
        states: list[EventState],
        articles: list[Article],
        claims: list[ExtractedEvent],
        method: Method | None = None,
    ) -> tuple[list[EventState], dict[str, Any]]:
        """Return the surviving states and diagnostics. ``states`` are modified in place."""
        t0 = time.perf_counter()
        diag: dict[str, Any] = defaultdict(int)
        nodes = [ClaimNode(i, a, c) for i, (a, c) in enumerate(zip(articles, claims))]
        by_id = {s.cluster_id: s for s in states}
        state_of = {aid: s.cluster_id for s in states for aid in s.supporting_article_ids}
        groups: list[Component] = []
        if len(nodes) > 1:
            vectors = np.vstack([self.embedder.encode(c.summary, normalize_embeddings=True) for c in claims])
            misses: list[tuple[float, int, int, str]] = []
            edges = conflict_edges(nodes, vectors, self.cfg, misses)
            diag["near_misses"] = len(misses)
            diag["near_miss_examples"] = [
                [s, kind, nodes[i].article.article_id, nodes[j].article.article_id] for s, i, j, kind in sorted(misses, reverse=True)[:40]
            ]
            diag["edge_sims"] = sorted(round(e.sim, 3) for e in edges)[:200]
            for e in edges:
                diag[f"edges_{e.kind}"] += 1
            groups = components(nodes, edges, state_of, self.cfg)
        diag["build_s"] = round(time.perf_counter() - t0, 3)
        self.settle(groups, nodes, by_id, state_of, method, diag)
        diag["seconds"] = round(time.perf_counter() - t0, 3)
        return list(by_id.values()), dict(diag)

    def settle(
        self,
        groups: list[Component],
        nodes: list[ClaimNode],
        by_id: dict[str, EventState],
        state_of: dict[str, str],
        method: Method | None,
        diag: dict[str, Any],
    ) -> None:
        """Read and solve each group, updating ``by_id`` and ``state_of`` in place."""
        method = method or self.cfg.resolver
        diag["resolver"] = method
        self.outdated = []
        decisions: list[dict[str, Any]] = []
        for group in groups:
            members = [nodes[i] for i in sorted(group.nodes)]
            reading = self._read(members)
            diag["groups_unread"] += not reading  # invalid or empty model output
            problem, statements, quotes = self._problem(members, reading, "date" in group.kinds)
            solution = solve(problem, method, Weights(contested_only=self.cfg.real_news_rules))
            outcome = self._apply(members, problem, solution, statements, quotes, by_id, state_of)
            diag[f"groups_{outcome}"] += 1
            if len({v for c in problem for v in c.values.items() if v[0] != OCCURRED}) or outcome != "consistent":
                decisions.append({
                    "articles": [m.article.article_id for m in members],
                    "claims": [{"values": c.values, "certainty": c.certainty, "corrects": list(c.corrects),
                                "copy_of": c.copy_of} for c in problem],
                    "accepted": solution.accepted, "outcome": outcome,
                })
        diag["groups"] = len(groups)
        diag["decisions"] = decisions

    def _read(self, members: list[ClaimNode]) -> list[dict[str, Any]]:
        key = tuple(m.article.article_id for m in members)
        if key not in self.readings:
            prompt, default = _reader_prompt(members, self.cfg.reader_excerpt, self.cfg.reader_dates), {"reports": []}
            if hasattr(self.llm, "complete_json_safe"):
                data = self.llm.complete_json_safe(READER_SYSTEM_PROMPT, prompt, default)
            else:
                data = self.llm.complete_json(READER_SYSTEM_PROMPT, prompt)
            rows = data.get("reports") if isinstance(data, dict) else None
            self.readings[key] = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
        return self.readings[key]

    def _problem(
        self, members: list[ClaimNode], reading: list[dict[str, Any]], dates: bool = False
    ) -> tuple[list[SolverClaim], dict[int, str], dict[int, str]]:
        """Turn the model's transcription into solver claims, dropping anything the source text does not carry."""
        found: dict[int, dict[str, Any]] = {}
        for r in reading:
            try:
                rid = int(r.get("id", -1))
            except (TypeError, ValueError):
                continue
            if 0 <= rid < len(members):
                found.setdefault(rid, r)
        corrects = {
            i: {int(x) for x in r["corrects"] if str(x).isdigit() and int(x) < i and int(x) in found}
            if isinstance(r.get("corrects"), list) else set() for i, r in found.items()
        }
        same = {i for i, r in found.items() if r.get("same_incident", True) is not False}
        if not same and self.cfg.real_news_rules:
            # "Another incident than the majority" cannot hold for every report. A report and what it corrects are one incident.
            same = {i for a, targets in corrects.items() if targets for i in (a, *targets)}
        rows = {i: r for i, r in found.items() if i in same}
        raw: dict[int, dict[str, str]] = {}
        quotes: dict[int, str] = {}
        for rid, r in rows.items():
            source = f"{members[rid].article.title}. {members[rid].article.content}"
            values: dict[str, str] = {}
            if r.get("occurred") is False:
                quote = str(r.get("quote") or "")
                if _quoted_denial(quote, source):
                    values[OCCURRED] = FALSE
                    quotes[rid] = quote
            else:
                cause = str(r.get("cause") or "").strip()
                if cause.lower() not in ("", "null", "none", "unknown") and mentions(source, cause):
                    values["cause"] = cause
                counts = r.get("counts")
                for noun, number in (counts.items() if isinstance(counts, dict) else ()):
                    digits = _figure(number) if self.cfg.real_news_rules else re.sub(r"[^\d.]", "", str(number)).strip(".")
                    if digits and self.cfg.real_news_rules and _is_addition(source, digits):
                        continue
                    if digits and mentions(source, digits):
                        values[f"count:{' '.join(sorted(content_tokens(str(noun))))}"] = digits
                if dates and self.cfg.reader_dates:
                    day = _iso(r.get("date"))
                    if day and day in resolve_dates(source, members[rid].article.publish_date):
                        values[DATE] = day.isoformat()
                if r.get("occurred") is True or values:
                    values[OCCURRED] = "true"
            raw[rid] = values
        # "injured workers" and "workers hurt and injured" are one measure.
        nouns = _group_values([a[6:] for _, v in sorted(raw.items()) for a in v if a.startswith("count:") and a[6:]])
        for rid, v in raw.items():
            raw[rid] = {f"count:{nouns[a[6:]]}" if a[6:] in nouns and a.startswith("count:") else a: x for a, x in v.items()}
        for attr in sorted({a for v in raw.values() for a in v if a not in (OCCURRED, DATE)}):
            rep = _group_values([v[attr] for _, v in sorted(raw.items()) if attr in v])
            for v in raw.values():
                if attr in v:
                    v[attr] = rep[v[attr]]

        problem: list[SolverClaim] = []
        texts: dict[int, set[str]] = {}
        for rid in sorted(rows):
            r = rows[rid]
            toks = content_tokens(members[rid].article.content)
            copy_of = next(
                (o for o, t in texts.items() if raw[o] == raw[rid] and jaccard(t, toks) >= self.cfg.same_text_jaccard), None
            )
            if copy_of is None:
                texts[rid] = toks
            # "Corrects" must mean a different claim: a report cannot correct one that asserts the same values.
            targets = {t for t in corrects[rid] if t in rows and (not raw[rid] or raw[t] != raw[rid])}
            certainty = str(r.get("certainty", "")).lower()
            problem.append(
                SolverClaim(rid, rid, raw[rid], certainty if certainty in CERTAINTIES else "reported",
                            tuple(sorted(targets)) if copy_of is None else (), copy_of)
            )
        return problem, {i: str(r.get("statement") or "").strip() for i, r in rows.items()}, quotes

    def _apply(
        self,
        members: list[ClaimNode],
        problem: list[SolverClaim],
        solution: Solution,
        statements: dict[int, str],
        quotes: dict[int, str],
        by_id: dict[str, EventState],
        state_of: dict[str, str],
    ) -> str:
        """Bring the states in line with the solution; returns a short outcome label for diagnostics."""
        incident = {members[c.id].article.article_id for c in problem}

        def state_for(claim_id: int) -> EventState | None:
            return by_id.get(state_of.get(members[claim_id].article.article_id, ""))

        involved: list[EventState] = []
        for c in problem:
            s = state_for(c.id)
            # A state mostly about something else is not rewritten on the strength of a minority claim.
            if s and s not in involved and 2 * len(incident & set(s.supporting_article_ids)) >= len(s.supporting_article_ids):
                involved.append(s)
        if not involved:
            return "no_state"

        if solution.accepted.get(OCCURRED) == FALSE:
            deniers = [c for c in problem if c.id in solution.claims and c.id in quotes]
            alleged = [s for s in involved if s.status != EventStatus.RETRACTED]
            if not deniers or not alleged:
                return "consistent"
            if not any(c.values.get(OCCURRED) == "true" for c in problem):
                return "consistent"  # nothing on record to retract
            winner = deniers[-1]
            target = next((s for s in involved if s.status == EventStatus.RETRACTED), state_for(winner.id))
            if target is None or target not in involved:
                return "no_state"
            text = statements.get(winner.id, "")
            summary = text if is_negated(text) else members[winner.id].claim.summary
            self._merge(target, involved, summary, EventStatus.RETRACTED, members[winner.id], by_id, state_of)
            return "retracted"

        by_claim = {c.id: c for c in problem}
        rejected: dict[str, set[str]] = defaultdict(set)
        for c in problem:
            for attr, val in c.values.items():
                if attr != OCCURRED and attr in solution.accepted and solution.accepted[attr] != val:
                    rejected[attr].add(val)
        if not rejected:
            return "consistent"
        if self.cfg.real_news_rules and DATE in rejected and not any(
            c.values.get(DATE) == solution.accepted[DATE] and any(by_claim[t].values.get(DATE) in rejected[DATE] for t in c.corrects)
            for c in problem
        ):
            # Reports of one long event name different days without contradicting each other.
            del rejected[DATE]
            if not rejected:
                return "consistent"
        accepted = {a: solution.accepted[a] for a in rejected}
        if self.cfg.real_news_rules:
            # "12,000" alone is no sign of an outdated text when the accepted figure is "12,000 to 19,000".
            rejected = {a: {v for v in vals if not content_tokens(v) <= content_tokens(accepted[a])} for a, vals in rejected.items()}
            self.outdated += [
                (v, accepted[a], members[c.id].article.article_id)
                for a, vals in rejected.items() if a.startswith("count:") for v in sorted(vals) for c in problem if c.values.get(a) == v
            ]

        day = _iso(accepted.pop(DATE, None))
        wrong_days = {_iso(v) for v in rejected.get(DATE, ())}
        stale_values = [v for a, vals in rejected.items() if a != DATE for v in vals]

        def clean(text: str) -> bool:
            return (
                all(mentions(text, v) for v in accepted.values())
                and not any(mentions(text, v) for v in stale_values)
                and not (day and wrong_days & explicit_dates(text, day))
            )

        live = [s for s in involved if s.status != EventStatus.RETRACTED]
        stale = [
            s for s in live
            if any(mentions(s.canonical_summary, v) for v in stale_values)
            or s.event_date in wrong_days
            or (day and wrong_days & explicit_dates(s.canonical_summary, day))
        ]
        if not stale and any(clean(s.canonical_summary) for s in live):
            return "consistent"
        winners = [c for c in problem if c.id in solution.claims and all(c.values.get(a) == v for a, v in accepted.items())
                   and (day is None or c.values.get(DATE) == day.isoformat())]
        # Newest first: the last report carrying the accepted values is the best worded for the timeline.
        for winner in reversed(winners):
            target = state_for(winner.id)
            if target is None or target not in live:
                continue
            options = [target.canonical_summary, statements.get(winner.id, ""), members[winner.id].claim.summary]
            for text in options + [_purge_stale_clauses(o) for o in options]:
                if clean(text):
                    self._merge(target, stale, text, EventStatus.REVISED, members[winner.id], by_id, state_of, day)
                    return "revised"
        return "no_clean_text"

    def _merge(
        self,
        target: EventState,
        others: list[EventState],
        summary: str,
        status: EventStatus,
        source: ClaimNode,
        by_id: dict[str, EventState],
        state_of: dict[str, str],
        day: date | None = None,
    ) -> None:
        dates: list[date] = [s.event_date for s in [target, *others] if s.event_date]
        previous, previous_date = target.canonical_summary, target.event_date
        target.canonical_summary, target.status = summary, status
        # Keep a date Phase 2 corrected; otherwise
        target.event_date = day or _corrected_date([target, *others]) or min(dates, default=target.event_date)  # the incident's date, not the correction's
        for other in others:
            if other is target:
                continue
            self.state_mgr.absorb_duplicate(target, other, source.article.article_id)
            for aid in other.supporting_article_ids:
                state_of[aid] = target.cluster_id
            by_id.pop(other.cluster_id, None)
        target.revision_history.append(
            RevisionRecord(
                source_article_id=source.article.article_id,
                action=RevisionAction.REVISE_CONFLICT,
                previous_summary=previous,
                new_summary=summary,
                previous_date=previous_date,
                new_date=target.event_date,
                new_status=status,
                rationale="Claim graph: accepted by the constraint solver.",
            )
        )
