"""ReviTLS-Fast on one test: chains, multisource, natural, natural2, t17, crisis or entities. Every system is scored on its timeline.

    python scripts/run_fast.py --suite chains --seed 20261229 --output outputs/v4/chains.json
    python scripts/run_fast.py --suite t17 --output outputs/v4/t17.json

chains       fictional corrections, one topic per chain (run_chain_comparison.py, strict score)
multisource  fictional incidents on which several sources disagree
natural      corrections that happened in the T17 and Crisis news (development data for the link rules)
natural2     corrections from the ENTITIES news, listed before any system saw them (docs/NATURAL2_PROTOCOL.md)
t17          full corpus; LLM-TLS and CHRONOS rows are read from outputs/final/summary.json
crisis       full corpus; both baselines are run again, because the stored rows used the 14 empty reference timelines
entities     the 11 topics at alphabetical positions 1, 5, 9, ..., all from the half held out while v4.2 was developed

The graph variants share the selection and the model's readings, so they differ only in the resolver.
"no graph" makes no model call. Seconds include selection, linking, reading and solving.
"""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_heldout_suite import HashEmbedder, StubLLM  # noqa: E402

from revitls.baselines.chronos import ClosedDomainCHRONOSBaseline  # noqa: E402
from revitls.baselines.llm_tls import TopicLLMTLSBaseline  # noqa: E402
from revitls.config import load_config  # noqa: E402
from revitls.evaluation.revision_metrics import _norm, _state_text  # noqa: E402
from revitls.evaluation.run_meta import ensure_same_run, git_commit  # noqa: E402
from revitls.evaluation.stats import exact_mcnemar_p, wilson_ci  # noqa: E402
from revitls.fast.pipeline import FastReviTLS  # noqa: E402
from revitls.schemas import Article, TimelineEntry  # noqa: E402

MAIN = "Fast + Z3"
VARIANTS = {"Fast, no graph": None, MAIN: "z3", "Fast + weighted": "weighted", "Fast + latest": "latest", "Fast + majority": "majority"}
SMALL = "Fast + Z3 (7B reader)"
SHORT = "Fast, no graph, 1 sentence"  # as many sentences per day as LLM-TLS
METRICS = ("date_f1", "concat_r1", "concat_r2", "ar1", "ar2")
CORPORA = ("t17", "crisis", "entities")
Case = tuple[str, bool, list[Article], int, Callable[[list[TimelineEntry]], dict[str, Any]]]


def score_multisource(timeline: list[TimelineEntry], case: Any) -> dict[str, Any]:
    text = " ".join(_state_text(e) for e in timeline)
    return {"ok": bool(timeline) and all(_norm(k) in text for k in case.keep) and not any(_norm(d) in text for d in case.drop)}


def load_cases(suite: str, seed: int) -> list[Case]:
    """(id, is a correction, articles, timeline length, scorer) for each case or topic."""
    if suite == "chains":
        from run_chain_comparison import chain_articles, score

        from revitls.revisions.heldout import HeldoutSpec, generate_heldout_suite

        arts, cases = generate_heldout_suite(HeldoutSpec(n_per_cell=10, seed=seed))
        return [(c.case_id, not c.is_negative, chain_articles(arts, c), 20, lambda tl, c=c: {"ok": score(tl, c)["strict"]}) for c in cases]
    if suite == "multisource":
        from revitls.revisions.heldout import PLACES, _background
        from revitls.revisions.multisource import generate_multisource_suite

        arts, multi = generate_multisource_suite(10, seed)
        out: list[Case] = []
        for k, c in enumerate(multi):
            own = [a for a in arts if a.article_id.startswith(c.case_id + "_")]
            place = next(p for p in PLACES if p in own[0].content)
            # Unrelated local news, so that a timeline without the cancelled incident is not simply empty.
            own += _background(c.case_id, place, own[0].publish_date, random.Random(seed + k))
            out.append((c.case_id, not c.is_negative, own, 20, lambda tl, c=c: score_multisource(tl, c)))
        return out
    if suite in ("natural", "natural2"):
        from revitls.revisions.natural import build_natural_suite, score_natural
        from revitls.revisions.natural2 import build_natural2_suite

        streams, natural = build_natural_suite() if suite == "natural" else build_natural2_suite()
        return [(c.case_id, not c.is_negative, streams[c.case_id], 20, lambda tl, c=c: score_natural([e.summary for e in tl], c)) for c in natural]

    from run_fullcorpus import filter_articles_by_timespan, load_articles, load_reference_timelines, score_timeline

    out = []
    folder = Path("data/processed", suite)
    files = sorted(folder.glob("*.jsonl"))
    if suite == "entities":
        if len(files) != 45:
            from revitls.news_tls import convert_dataset_root

            raw = Path("data/raw/entities")
            if not raw.is_dir():
                raise SystemExit(f"{raw.resolve()} does not exist. Run scripts/download_entities.py.")
            print(f"Converting {raw.resolve()} -> {folder.resolve()}", flush=True)
            made = convert_dataset_root(raw, folder)
            files = sorted(folder.glob("*.jsonl"))
            if len(files) != 45:
                raise SystemExit(f"{folder.resolve()} has {len(files)} of 45 topics after converting {len(made)}: {sorted(made)[:5]} ...")
        files = files[1::4]
    for f in sorted(files, key=lambda f: f.stat().st_size):
        refs = load_reference_timelines(Path("data/raw", suite, f.stem, "timelines.jsonl"))
        arts = filter_articles_by_timespan(load_articles(f), [x for r in refs for x in r])
        out.append((f.stem, True, arts, max(1, round(sum(map(len, refs)) / len(refs))), lambda tl, refs=refs: score_timeline(tl, refs)))
    if not out:
        raise SystemExit(f"data/processed/{suite} is empty. Run scripts/prepare_datasets.py first.")
    return out


def reference_sentences(suite: str, topic: str) -> int:
    """Mean number of sentences per day in the topic's reference timelines, the length given to a system in this task."""
    from revitls.evaluation.tls_metrics import load_reference_timelines

    refs = load_reference_timelines(Path("data/raw", suite, topic, "timelines.jsonl"))
    return max(1, round(statistics.fmean(sum(len(s) for _, s in r) / len(r) for r in refs)))


def print_cases(rows: dict[str, list[dict[str, Any]]]) -> None:
    def oks(name: str, positive: bool = True) -> list[int]:
        return [int(r["ok"]) for r in rows[name] if r["positive"] is positive]

    print("\n| system | corrections [95% CI] | controls kept | seconds | gained/lost by Fast + Z3 | McNemar p |\n|---|---|---|---|---|---|")
    ref = oks(MAIN)
    for name, rs in rows.items():
        xs, neg = oks(name), oks(name, False)
        lo, hi = wilson_ci(sum(xs), len(xs))
        print(f"| {name} | {sum(xs)}/{len(xs)} [{lo:.2f}, {hi:.2f}] | {sum(neg)}/{len(neg)} | {sum(r['seconds'] for r in rs):.0f} "
              f"| {sum(a > b for a, b in zip(ref, xs))}/{sum(a < b for a, b in zip(ref, xs))} | {exact_mcnemar_p(ref, xs):.3g} |")


def print_corpus(suite: str, rows: dict[str, list[dict[str, Any]]]) -> None:
    final = json.loads(Path("outputs/final/summary.json").read_text(encoding="utf-8"))["datasets"]["t17"]["per_topic"] if suite == "t17" else {}
    topics = [r["case_id"] for r in rows[MAIN]]
    table = {n: {r["case_id"]: r for r in rs} for n, rs in rows.items()}
    for name in ("LLM-TLS (7B)", "CHRONOS (7B)"):
        # Topics rerun here (reused article ids) replace the older rows.
        table[name] = {t: table.get(name, {}).get(t) or {**final[t][name], "seconds": final[t][name]["time_s"]} for t in topics}
    print("\n| system | " + " | ".join(METRICS) + " | seconds/topic | total s |\n|" + "---|" * (len(METRICS) + 3))
    for name, by_topic in table.items():
        secs = [by_topic[t]["seconds"] for t in topics]
        print(f"| {name} | " + " | ".join(f"{statistics.fmean(by_topic[t][m] for t in topics):.4f}" for m in METRICS)
              + f" | {statistics.fmean(secs):.0f} | {sum(secs):.0f} |")
    print("\n| topic | Date-F1 fast | Date-F1 LLM-TLS | s fast | s LLM-TLS | s CHRONOS | groups read | revised/retracted |\n|" + "---|" * 8)
    for t in topics:
        a, b, c = table[MAIN][t], table["LLM-TLS (7B)"][t], table["CHRONOS (7B)"][t]
        g = a["diagnostics"]["graph"]
        print(f"| {t} | {a['date_f1']:.3f} | {b['date_f1']:.3f} | {a['seconds']:.0f} | {b['seconds']:.0f} | {c['seconds']:.0f} "
              f"| {g.get('groups', 0)} | {g.get('groups_revised', 0)}/{g.get('groups_retracted', 0)} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, choices=["chains", "multisource", "natural", "natural2", *CORPORA])
    ap.add_argument("--config", default="configs/revitls_fast.yaml")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--reference-sentences", action="store_true", help="corpora: sentences per day as in the reference timelines")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only")
    ap.add_argument("--require-change", action="store_true", help="fail unless the graph revised or retracted something")
    ap.add_argument("--dry-run", action="store_true", help="stub LLM + hashing embedder")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing output file")
    args = ap.parse_args()
    corpus = args.suite in CORPORA
    cfg = load_config(args.config)
    if args.dry_run:
        llm_7b: Any = StubLLM()
        llm_14b: Any = llm_7b
        embedder: Any = HashEmbedder()
    else:
        from sentence_transformers import SentenceTransformer

        from revitls.llm.client import LLMClient

        llm_7b, llm_14b = LLMClient(cfg.llm, use_cache=False), LLMClient(cfg.verifier_llm or cfg.llm, use_cache=False)
        embedder = SentenceTransformer(cfg.embedding.model_name, device=cfg.embedding.device)  # baselines only

    cases = load_cases(args.suite, args.seed)[: args.limit or None]
    meta = {"suite": args.suite, "config": args.config, "seed": args.seed, "n_cases": len(cases), "dry_run": args.dry_run, "reference_sentences": args.reference_sentences,
            "switches": {"fast": cfg.fast.model_dump(), "graph": cfg.graph.model_dump()}, "git_commit": git_commit()}
    result: dict[str, Any] = {"meta": meta, "systems": {}}
    if args.output.exists() and not args.fresh:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        ensure_same_run(result["meta"], meta, args.output)
        if (result["meta"]["suite"], result["meta"]["n_cases"]) != (args.suite, len(cases)):
            raise SystemExit(f"{args.output} holds other cases. Use --fresh.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict[str, Any]]] = result["systems"]

    def add(name: str, case: Case, timeline: list[TimelineEntry], seconds: float, **extra: Any) -> None:
        rows.setdefault(name, []).append({
            "case_id": case[0], "positive": case[1], **case[4](timeline), "seconds": round(seconds, 3),
            "timeline": [f"{e.event_date} {e.summary}" for e in timeline], **extra})

    def save() -> None:
        args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    def warm_up(llm: Any) -> None:  # loading a model into memory is not part of any system's time
        llm.complete_json_safe("Return valid JSON only.", 'Return {"ok": true}.', {})

    n = len(cases)
    readers = {MAIN: llm_14b, SMALL: llm_7b}
    # One model at a time: the card need not hold both.
    for system, llm in readers.items():
        names = list(VARIANTS) if system == MAIN else [SMALL]
        if all(len(rows.get(x, [])) == n for x in names):
            continue
        for x in names:
            rows.pop(x, None)
        if not args.dry_run:
            warm_up(llm)
        for i, case in enumerate(cases, start=1):
            own = cfg if not (corpus and args.reference_sentences) else cfg.model_copy(
                update={"fast": cfg.fast.model_copy(update={"sentences_per_day": reference_sentences(args.suite, case[0])})})
            fast = FastReviTLS(own, llm, llm)
            t0 = time.perf_counter()
            fast.prepare(case[2], case[3])
            base = time.perf_counter() - t0
            order = {MAIN: "z3", **VARIANTS} if system == MAIN else {SMALL: "z3"}
            read_s = 0.0
            for name, resolver in order.items():
                timeline, _ = fast.finish(resolver)  # type: ignore[arg-type]
                diag = fast.last_diagnostics
                if resolver == "z3":
                    read_s = diag["graph"]["seconds"]  # the only pass that calls the model
                extra = {"diagnostics": diag, **({"readings": list(fast.graph.readings.values())} if resolver == "z3" else {})}
                add(name, case, timeline, base + (read_s if resolver else 0.0), **extra)
            if corpus or i % 20 == 0:
                print(f"[{system}] {i}/{n} {case[0]} {base + read_s:.1f}s", flush=True)
        save()

    if corpus and len(rows.get(SHORT, [])) != n:
        rows.pop(SHORT, None)
        one = cfg.model_copy(update={"fast": cfg.fast.model_copy(update={"sentences_per_day": 1})})
        for case in cases:
            t0 = time.perf_counter()
            timeline, _ = FastReviTLS(one, None, None, use_graph=False).run_stream(case[2], case[3])
            add(SHORT, case, timeline, time.perf_counter() - t0)
        save()

    baselines: dict[str, Callable[[], Any]] = {
        "LLM-TLS (7B)": lambda: TopicLLMTLSBaseline(llm=llm_7b, embedder=embedder),
        "CHRONOS (7B)": lambda: ClosedDomainCHRONOSBaseline(llm=llm_7b, embedder=embedder),
    }
    # On T17 the stored baseline rows are reused, except CHRONOS on the two topics whose article ids clashed.
    todo = {name: cases for name in baselines} if args.suite != "t17" else {"CHRONOS (7B)": [c for c in cases if c[0] in ("syria", "libya")]}
    for name, subset in todo.items():
        done = {r["case_id"] for r in rows.get(name, [])}
        if len(done) == len(subset):
            continue
        if not args.dry_run:
            warm_up(llm_7b)
        for i, case in enumerate(subset, start=1):
            if case[0] in done:
                continue
            t0 = time.perf_counter()
            timeline, _ = baselines[name]().run_stream(case[2], num_dates=case[3])
            add(name, case, timeline, time.perf_counter() - t0)
            if corpus:  # a topic can take an hour: keep every finished one
                save()
                print(f"[{name}] {i}/{len(subset)} {case[0]} {rows[name][-1]['seconds']:.0f}s", flush=True)
        save()
        print(f"[{name}] done", flush=True)

    ordered = {k: rows[k] for k in (*VARIANTS, SMALL, SHORT, *baselines) if k in rows}
    print_corpus(args.suite, ordered) if corpus else print_cases(ordered)
    graphs = [r["diagnostics"]["graph"] for r in rows[MAIN]]
    read, unread = (sum(g.get(k, 0) for g in graphs) for k in ("groups", "groups_unread"))
    changed = sum(g.get("groups_revised", 0) + g.get("groups_retracted", 0) for g in graphs)
    print(f"\ngroups read {read}, unreadable answers {unread}, changed the timeline {changed}")
    if args.require_change and not changed:
        raise SystemExit("The graph changed nothing. Send " + str(args.output))
    if not args.dry_run and read and 2 * unread > read:
        raise SystemExit("The reader returned no usable JSON for most groups. Send " + str(args.output))


if __name__ == "__main__":
    main()
