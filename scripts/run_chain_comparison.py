"""ReviTLS, LLM-TLS and CHRONOS on the correction suite, scored on the emitted timeline text only.

Differs from run_heldout_suite.py in two ways that matter for CHRONOS:
  * every chain is its own topic (CHRONOS retrieves a fixed number of articles per topic, so 110 unrelated
    chains in one stream would starve it);
  * scoring reads the timeline a user would see, not ReviTLS's internal state labels.

    python scripts/run_chain_comparison.py --output outputs/v2/chains_s2.json

Two scores per positive chain:
  strict   the superseded wording appears nowhere in the timeline;
  lenient  an entry may mention it while denying or replacing it ("no evidence of a dam breach").
Both require the corrected fact to be present (except retractions, which have none).
"""

import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_heldout_suite import HashEmbedder, StubLLM  # noqa: E402

from revitls.baselines.chronos import ClosedDomainCHRONOSBaseline  # noqa: E402
from revitls.baselines.llm_tls import TopicLLMTLSBaseline  # noqa: E402
from revitls.config import load_config  # noqa: E402
from revitls.evaluation.revision_metrics import _norm, _state_text  # noqa: E402
from revitls.evaluation.run_meta import ensure_same_run, git_commit, switch_values  # noqa: E402
from revitls.evaluation.stats import exact_mcnemar_p, holm_adjust, wilson_ci  # noqa: E402
from revitls.fast.dates import explicit_dates  # noqa: E402
from revitls.pipeline.runner import ReviTLSPipeline  # noqa: E402
from revitls.revisions.heldout import PLACES, SITES, HeldoutSpec, generate_heldout_suite  # noqa: E402
from revitls.schemas import Article, TimelineEntry  # noqa: E402

REFERENCE = "ReviTLS"
_DENIES = re.compile(
    r"\b(no|not|never|didn't|wasn't|false|untrue|den(?:y|ied|ies)|debunk\w*|retract\w*|refut\w*|rul(?:ed|ing) out|"
    r"incorrect\w*|unfounded)\b"
)
# "No official confirmation" reports a rumour as still open; it does not deny it.
_UNCONFIRMED = re.compile(
    r"\b(?:no|not|never|without)\b(?:\s+\w+){0,3}\s+(?:confirm\w*|verif\w*|specif\w*|provide\w*|details?|clear)\b"
)


def chain_articles(articles: list[Article], case: Any) -> list[Article]:
    """The chain plus its background news, relabelled with a neutral topic that names only the location.

    Background items that happen to be published on a date being scored are dropped for every system:
    their timeline entry would otherwise count as the corrected (or superseded) date.
    """
    facts = [_norm(f) for f in (case.stale_fact_substring.strip(), case.expected_final_fact.strip()) if f]

    def confounds(a: Article) -> bool:
        text = _norm(f"{a.publish_date} {a.title} {a.content}")
        return a.article_id.startswith("bg_") and any(f in text for f in facts)

    prefixes = (f"{case.case_id}_", f"bg_{case.case_id}_")
    own = [a for a in articles if a.article_id.startswith(prefixes) and not confounds(a)]
    text = " ".join(f"{a.title} {a.content}" for a in own if not a.article_id.startswith("bg_")).lower()
    place = next((p for p in PLACES if p.lower() in text), "")
    site = next((s for s in SITES if s.lower() in text), "")
    topic = " ".join(part for part in (place, site) if part) or "local news"
    return [a.model_copy(update={"topic": topic}) for a in own]


def score(timeline: list[TimelineEntry], case: Any) -> dict[str, bool]:
    texts = [_state_text(e) for e in timeline]
    expected, stale = _norm(case.expected_final_fact.strip()), _norm(case.stale_fact_substring.strip())
    has_expected = bool(expected) and any(expected in t for t in texts)
    if case.is_negative:
        return {"strict": has_expected, "lenient": has_expected}
    needs_fact = case.kind != "retraction"
    # A superseded day also counts when it is written out ("on 14 May 2036") under another entry date.
    day = date.fromisoformat(stale) if re.fullmatch(r"\d{4}-\d\d-\d\d", stale) else None
    mentions = [t for t, e in zip(texts, timeline) if (stale and stale in t) or (day and day in explicit_dates(e.summary, day))]
    asserts = [t for t in mentions if not (_DENIES.search(_UNCONFIRMED.sub(" ", t)) or (expected and expected in t))]
    ok = bool(texts) and (has_expected or not needs_fact)
    return {"strict": ok and not mentions, "lenient": ok and not asserts}


def build_systems(cfg: Any, llm_7b: Any, llm_14b: Any, plain_14b: Any, embedder: Any) -> dict[str, Callable[[], Any]]:
    return {
        REFERENCE: lambda: ReviTLSPipeline(cfg, llm=llm_7b, embedder=embedder, verifier_llm=llm_14b),
        "LLM-TLS (7B)": lambda: TopicLLMTLSBaseline(llm=llm_7b, embedder=embedder),
        "LLM-TLS (14B)": lambda: TopicLLMTLSBaseline(llm=plain_14b, embedder=embedder),
        "CHRONOS (7B)": lambda: ClosedDomainCHRONOSBaseline(llm=llm_7b, embedder=embedder),
        "CHRONOS (14B)": lambda: ClosedDomainCHRONOSBaseline(llm=plain_14b, embedder=embedder),
    }


def print_table(systems: dict[str, Any]) -> None:
    def outcomes(name: str, key: str) -> list[int]:
        return [int(r[key]) for r in systems[name]["per_case"] if r["positive"]]

    others = [n for n in systems if n != REFERENCE]
    pvals = {}
    if REFERENCE in systems:
        for key in ("strict", "lenient"):
            raw = [exact_mcnemar_p(outcomes(REFERENCE, key), outcomes(n, key)) for n in others]
            pvals[key] = dict(zip(others, holm_adjust(raw)))
    print("\n| system | strict [95% CI] | lenient [95% CI] | negatives kept | seconds | p strict / lenient (Holm) |")
    print("|---|---|---|---|---|---|")
    for name, s in systems.items():
        cells = []
        for key in ("strict", "lenient"):
            xs = outcomes(name, key)
            lo, hi = wilson_ci(sum(xs), len(xs))
            cells.append(f"{sum(xs)}/{len(xs)} [{lo:.2f}, {hi:.2f}]")
        neg = [int(r["strict"]) for r in s["per_case"] if not r["positive"]]
        p = " / ".join(f"{pvals[k][name]:.3g}" for k in pvals) if name in others and pvals else "ref"
        print(f"| {name} | {cells[0]} | {cells[1]} | {sum(neg)}/{len(neg)} | {s['seconds']:.0f} | {p} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/hybrid_revitls_v2_final.yaml")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--n-per-cell", type=int, default=10)
    ap.add_argument("--systems", default="", help="comma-separated subset")
    ap.add_argument("--limit-cases", type=int, default=0, help="smoke test: first N chains only")
    ap.add_argument("--dry-run", action="store_true", help="stub LLM + hashing embedder")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing output file")
    args = ap.parse_args()

    articles, cases = generate_heldout_suite(HeldoutSpec(n_per_cell=args.n_per_cell, seed=args.seed))
    cases = cases[: args.limit_cases or None]
    cfg = load_config(args.config)
    cfg.timeline.deduplicate_dates = False
    if args.dry_run:
        cfg.retrieval.cross_encoder_model = None
        cfg.embedding.device = "cpu"
        llm_7b: Any = StubLLM()
        llm_14b: Any = llm_7b
        plain_14b: Any = llm_7b
        embedder: Any = HashEmbedder()
    else:
        from sentence_transformers import SentenceTransformer

        from revitls.llm.client import LLMClient

        llm_7b = LLMClient(cfg.llm, use_cache=False)
        verifier_cfg = cfg.verifier_llm or cfg.llm
        llm_14b = LLMClient(verifier_cfg, use_cache=False)
        # Baselines must not inherit the v2 stop sequence.
        plain_14b = LLMClient(verifier_cfg.model_copy(update={"stop_before_rationale": False}), use_cache=False)
        embedder = SentenceTransformer(cfg.embedding.model_name, device=cfg.embedding.device)

    meta = {
        "suite": "heldout_v1, one topic per chain", "config": args.config, "seed": args.seed,
        "n_per_cell": args.n_per_cell, "n_cases": len(cases), "dry_run": args.dry_run,
        "switches": switch_values(cfg), "git_commit": git_commit(),
    }
    result: dict[str, Any] = {"meta": meta, "systems": {}}
    if args.output.exists() and not args.fresh:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        ensure_same_run(result["meta"], meta, args.output)
        if result["meta"]["n_cases"] != len(cases):
            raise SystemExit(f"{args.output} covers {result['meta']['n_cases']} chains, not {len(cases)}. Use --fresh.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    wanted = {s.strip() for s in args.systems.split(",") if s.strip()}
    for name, factory in build_systems(cfg, llm_7b, llm_14b, plain_14b, embedder).items():
        if name in result["systems"] or (wanted and name not in wanted):
            continue
        rows, seconds = [], 0.0
        for i, case in enumerate(cases, start=1):
            runner = factory()
            t0 = time.perf_counter()
            timeline, _ = runner.run_stream(chain_articles(articles, case), num_dates=20)
            seconds += time.perf_counter() - t0
            rows.append({
                "case_id": case.case_id, "kind": case.kind, "cue": case.cue, "revision_type": case.revision_type,
                "positive": not case.is_negative, **score(timeline, case),
                "timeline": [f"{e.event_date} {e.summary[:300]}" for e in timeline],
            })
            if i % 20 == 0:
                print(f"[{name}] {i}/{len(cases)} chains, {seconds:.0f}s", flush=True)
        result["systems"][name] = {"seconds": round(seconds, 1), "git_commit": meta["git_commit"], "per_case": rows}
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print_table(result["systems"])


if __name__ == "__main__":
    main()
