"""Mutable EventState lifecycle management and revision tracking."""

from datetime import date
import re
from typing import Optional

from revitls.pipeline.classifier import ClassificationResult
from revitls.schemas import (
    EventState,
    EventStatus,
    ExtractedEvent,
    RevisionAction,
    RevisionRecord,
)


def _purge_stale_clauses(summary: str) -> str:
    """Remove trailing comparative/superseded clauses so only the verified current fact remains."""
    cleaned = re.sub(
        r",?\s*(?:not\s+\d{4}-\d{2}-\d{2}[^.]*|superseding\s+(?:the\s+)?(?:earlier|preliminary|previous|\$?\d)[^.]*|rather\s+than[^.]*)",
        "",
        summary,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",?\s*(?:ruling\s+out|ruled\s+out|retracting|overturning|rejecting)\s+(?:the\s+)?(?:initial|earlier|preliminary|previous)[^.]*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",\s*not\s+(?:a|an|the)?\s*[^,]+,",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",?\s*(?:up\s+from|down\s+from|instead\s+of|previously\s+(?:estimated|reported|stated|pegged)\s+(?:at|as)?)\s+[^.,;]+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"retracted\s+the\s+.*?\s+(?:theory|hypothesis|claim|estimate)\s+and\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"(?:ruled\s+out|ruling\s+out)\s+[^,.]*?(?:,\s*(?:and\s+)?|\s+and\s+)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


class EventStateManager:
    """Applies incremental updates, progressions, and revisions to EventState objects."""

    def __init__(
        self,
        purge_mode: str = "clause",
        guarded_retract: bool = False,
        disable_retract: bool = False,
        overwrite_only: bool = False,
    ) -> None:
        self.purge_mode = purge_mode
        self.guarded_retract = guarded_retract
        self.disable_retract = disable_retract
        self.overwrite_only = overwrite_only

    def create_state(self, cluster_id: str, topic: str, event: ExtractedEvent) -> EventState:
        """Initialize a new EventState from an isolated event claim."""
        return EventState(
            cluster_id=cluster_id,
            topic=topic,
            event_date=event.event_date or event.publish_date,
            canonical_summary=event.summary,
            status=EventStatus.ACTIVE,
            entities=list(event.entities),
            key_facts=dict(event.key_facts),
            slots=dict(event.slots),
            supporting_article_ids=[event.source_article_id],
            corroboration_count=1,
            last_updated=event.publish_date,
        )

    def absorb_duplicate(self, target: EventState, duplicate: EventState, source_article_id: str) -> None:
        """Fold a duplicate of the superseded claim into its corrected state, keeping a log entry."""
        known = set(target.supporting_article_ids)
        target.supporting_article_ids += [a for a in duplicate.supporting_article_ids if a not in known]
        target.corroboration_count += duplicate.corroboration_count
        target.last_updated = max(target.last_updated, duplicate.last_updated)
        target.revision_history.append(
            RevisionRecord(
                source_article_id=source_article_id,
                action=RevisionAction.CORROBORATE,
                previous_summary=duplicate.canonical_summary,
                new_summary=target.canonical_summary,
                previous_date=duplicate.event_date,
                new_date=target.event_date,
                new_status=target.status,
                rationale=f"Merged duplicate state {duplicate.cluster_id} that still carried the superseded claim.",
            )
        )

    def apply_action(
        self,
        state: EventState,
        event: ExtractedEvent,
        classification: ClassificationResult,
        resolved_summary: Optional[str] = None,
        resolved_date: Optional[date] = None,
        resolved_status: Optional[EventStatus] = None,
    ) -> EventState:
        """Mutate and return the updated EventState while recording revision history."""
        if event.source_article_id not in state.supporting_article_ids:
            state.supporting_article_ids.append(event.source_article_id)

        if classification.action == RevisionAction.CORROBORATE:
            state.corroboration_count += 1
            state.last_updated = max(state.last_updated, event.publish_date)
            return state

        prev_summary = state.canonical_summary
        prev_date = state.event_date

        low_sum = f"{event.summary} {resolved_summary or ''}".lower()
        has_negated_occurrence = bool(
            re.search(
                r"debunk|false (?:rumou?r|report|alarm)|reports? (?:were|was) false|never (?:occurred|happened)"
                r"|no[^.]{0,50}(?:occurred|took place|happened)|did not (?:occur|happen|take place)",
                low_sum,
            )
        )
        # The verifier's evidence-grounded status takes precedence. Lexical
        # negation in a summary is not sufficient to retract an event: it may
        # describe a denial, quotation, or correction about a real milestone.
        # A RETRACTED lifecycle transition is allowed only when the verifier
        # returned RETRACTED after source-quote validation. Classifier labels and
        # lexical cues alone cannot irreversibly remove an event.
        is_retraction = resolved_status == EventStatus.RETRACTED

        if classification.action == RevisionAction.UPDATE_PROGRESS:
            if is_retraction and not self.disable_retract:
                new_summary = resolved_summary or event.summary
                new_date = resolved_date or state.event_date
                if self.guarded_retract and state.corroboration_count >= 3 and not has_negated_occurrence:
                    state.status = EventStatus.REVISED
                else:
                    state.status = EventStatus.RETRACTED
            else:
                new_summary = resolved_summary or f"{state.canonical_summary} {event.summary}".strip()
                new_date = resolved_date or state.event_date
                state.status = resolved_status or EventStatus.ACTIVE
                if self.disable_retract and state.status == EventStatus.RETRACTED:
                    state.status = EventStatus.REVISED
        elif classification.action == RevisionAction.REVISE_CONFLICT:
            if self.overwrite_only:
                new_summary = (resolved_summary or event.summary).strip()
            elif self.purge_mode == "claim_span":
                # Keep resolved_summary intact without aggressive regex clause stripping;
                # retain non-overlapping context sentences from prev_summary if they share <40% tokens.
                base_new = (resolved_summary or event.summary).strip()
                new_toks = {t.lower().strip(".,:;()\"'") for t in base_new.split() if len(t) >= 4}
                prev_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prev_summary) if s.strip()]
                kept_prev = []
                for sent in prev_sents:
                    s_toks = {t.lower().strip(".,:;()\"'") for t in sent.split() if len(t) >= 4}
                    overlap = len(s_toks & new_toks) / max(1, len(s_toks))
                    if overlap < 0.40 and not any(w in sent.lower() for w in ("estimate", "reportedly", "rumor", "unconfirmed")):
                        kept_prev.append(sent)
                new_summary = f"{base_new} {' '.join(kept_prev[:1])}".strip() if kept_prev else base_new
            else:
                clean_evt = _purge_stale_clauses(event.summary)
                if resolved_summary:
                    clean_res = _purge_stale_clauses(resolved_summary)
                    evt_nums = set(re.findall(r"\d[\d,]*", clean_evt))
                    res_nums = set(re.findall(r"\d[\d,]*", clean_res))
                    if evt_nums and not res_nums:
                        new_summary = clean_evt
                    else:
                        new_summary = clean_res
                else:
                    new_summary = clean_evt
            new_date = resolved_date or event.event_date or state.event_date
            if is_retraction and not self.disable_retract:
                if self.guarded_retract and state.corroboration_count >= 3 and not has_negated_occurrence:
                    state.status = EventStatus.REVISED
                else:
                    state.status = EventStatus.RETRACTED
            else:
                state.status = resolved_status or EventStatus.REVISED
                if self.disable_retract and state.status == EventStatus.RETRACTED:
                    state.status = EventStatus.REVISED
        else:
            return state

        state.canonical_summary = new_summary
        state.event_date = new_date
        state.last_updated = max(state.last_updated, event.publish_date)
        state.entities = sorted(set(state.entities) | set(event.entities))
        state.key_facts.update(event.key_facts)
        state.slots.update(event.slots)

        state.revision_history.append(
            RevisionRecord(
                source_article_id=event.source_article_id,
                action=classification.action,
                revision_type=classification.revision_type,
                previous_summary=prev_summary,
                new_summary=new_summary,
                previous_date=prev_date,
                new_date=new_date,
                new_status=state.status,
                rationale=classification.rationale,
            )
        )
        return state
