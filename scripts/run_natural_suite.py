"""Every system on corrections that really happened in the T17 and Crisis news (see revisions/natural.py).

    python scripts/run_natural_suite.py --config configs/hybrid_revitls_v31_loose.yaml --output outputs/v31/natural.json
    python scripts/run_natural_suite.py --list outputs/dry/natural_cases.md      # the cases, for checking by hand

Each case is its own article stream. Scoring reads only the text of the emitted timeline:
  correction  the new value is there and no entry gives the old value alone;
  control     the figures of both events are there.
Results are also given without the cases listed in natural.DOUBTFUL. --diagnose needs only the 7B model and the
embedder: it shows whether the extracted claims carry the figures and whether the graph links old to new.
The graph variants share Phase 1, Phase 2 and the model's readings, so they differ only in the resolver.
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from run_heldout_suite import HashEmbedder, StubLLM  # noqa: E402

from revitls.baselines.chronos import ClosedDomainCHRONOSBaseline  # noqa: E402
from revitls.baselines.llm_tls import TopicLLMTLSBaseline  # noqa: E402
from revitls.config import load_config  # noqa: E402
from revitls.graph.builder import ClaimNode, conflict_edges  # noqa: E402
from revitls.evaluation.run_meta import ensure_same_run, git_commit, switch_values  # noqa: E402
from revitls.evaluation.stats import exact_mcnemar_p, holm_adjust, wilson_ci  # noqa: E402
from revitls.pipeline.runner import ReviTLSPipeline  # noqa: E402
from revitls.revisions.natural import DOUBTFUL, build_natural_suite, score_natural  # noqa: E402
from revitls.schemas import Article  # noqa: E402

REFERENCE = "ReviTLS graph + Z3"
NO_GRAPH = "ReviTLS without graph"
RESOLVERS = {REFERENCE: "z3", "graph + weighted vote": "weighted", "graph + latest": "latest", "graph + majority": "majority"}
NUM_DATES = 20


def write_list(path: Path) -> None:
    streams, cases = build_natural_suite()
    lines = ["# Real correction cases", "", "Check for each: do both figures measure the same thing, and is the new one really the later value?", ""]
    for c in cases:
        lines += [f"## {c.case_id} ({c.source}, {'control: two events' if c.is_negative else 'correction'})", ""]
        lines += [f"- **{a.article_id.split('_')[-2]}** {a.publish_date}: {a.content}" for a in streams[c.case_id] if "_bg_" not in a.article_id]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {path}")


def diagnose(streams: dict[str, list[Article]], cases: list[Any], cfg: Any, llm: Any, embedder: Any, path: Path) -> None:
    """Fail unless at least one real correction gets an edge between an old and a new report."""
    from revitls.pipeline.extractor import EventExtractor

    extractor, rows = EventExtractor(llm), []
    print("| case | old figure in claims | new figure in claims | max sim | median sim | old-new edges |\n|---|---|---|---|---|---|")
    for case in cases:
        arts = sorted(streams[case.case_id], key=lambda a: (a.publish_date, a.article_id))
        kinds = [a.article_id.split("_")[-2] for a in arts]
        claims = [extractor.extract(a) for a in arts]
        vectors = np.vstack([embedder.encode(c.summary, normalize_embeddings=True) for c in claims])
        nodes = [ClaimNode(i, a, c) for i, (a, c) in enumerate(zip(arts, claims))]
        old, new = ([i for i, k in enumerate(kinds) if k == want] for want in ("old", "new"))
        sims = [float(vectors[i] @ vectors[j]) for i in old for j in new]
        found = [e.kind for e in conflict_edges(nodes, vectors, cfg.graph) if {kinds[e.a], kinds[e.b]} == {"old", "new"}]
        rows.append({"case_id": case.case_id, "positive": not case.is_negative,
                     "old_kept": sum(case.old.said_in(claims[i].summary) for i in old), "n_old": len(old),
                     "new_kept": sum(case.new.said_in(claims[i].summary) for i in new), "n_new": len(new),
                     "max_sim": round(max(sims), 3), "median_sim": round(float(np.median(sims)), 3), "edges": found,
                     "claims": [f"{k} {c.event_date} {c.summary}" for k, c in zip(kinds, claims)]})
        r = rows[-1]
        print(f"| {r['case_id']} | {r['old_kept']}/{r['n_old']} | {r['new_kept']}/{r['n_new']} | {r['max_sim']} | {r['median_sim']} "
              f"| {', '.join(f'{k} {found.count(k)}' for k in sorted(set(found))) or '-'} |", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"git_commit": git_commit(), "cases": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    linked = sum(bool(r["edges"]) for r in rows if r["positive"])
    print(f"{linked}/{sum(r['positive'] for r in rows)} corrections have an old-new edge")
    if not linked:
        raise SystemExit("The graph links no real correction, so the long stages cannot show anything. Send " + str(path))


def print_table(systems: dict[str, Any]) -> None:
    def oks(name: str, positive: bool = True, clear_only: bool = False) -> list[int]:
        return [int(r["ok"]) for r in systems[name]["per_case"]
                if r["positive"] is positive and not (clear_only and r["case_id"] in DOUBTFUL)]

    others = [n for n in systems if n != REFERENCE]
    raw = [exact_mcnemar_p(oks(REFERENCE), oks(n)) for n in others]
    p = dict(zip(others, zip(raw, holm_adjust(raw))))
    print("\n| system | corrections [95% CI] | clear cases only | old value left | controls kept | seconds | gained/lost by Z3 | p / Holm |")
    print("|---|---|---|---|---|---|---|---|")
    for name, s in systems.items():
        xs, neg, clear = oks(name), oks(name, False), oks(name, clear_only=True)
        lo, hi = wilson_ci(sum(xs), len(xs))
        left = sum(r["old_left"] for r in s["per_case"] if r["positive"])
        tail = "ref | - |"
        if name in p:
            ref = oks(REFERENCE)
            tail = f"{sum(a > b for a, b in zip(ref, xs))}/{sum(a < b for a, b in zip(ref, xs))} | {p[name][0]:.3g} / {p[name][1]:.3g} |"
        print(f"| {name} | {sum(xs)}/{len(xs)} [{lo:.2f}, {hi:.2f}] | {sum(clear)}/{len(clear)} | {left} | {sum(neg)}/{len(neg)} | {s['seconds']:.0f} | {tail}")
    names = list(systems)
    print("\n| case | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for i, row in enumerate(systems[names[0]]["per_case"]):
        print(f"| {row['case_id']} | " + " | ".join("+" if systems[n]["per_case"][i]["ok"] else "-" for n in names) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/hybrid_revitls_v31_loose.yaml")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--list", type=Path, help="write the cases to this Markdown file and stop")
    ap.add_argument("--limit-cases", type=int, default=0, help="smoke test: first N cases only")
    ap.add_argument("--diagnose", action="store_true", help="only extract and link; no 14B call")
    ap.add_argument("--baselines-from", type=Path, help="copy LLM-TLS and CHRONOS results from this file (they ignore --config)")
    ap.add_argument("--dry-run", action="store_true", help="stub LLM + hashing embedder")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing output file")
    args = ap.parse_args()
    if args.list:
        return write_list(args.list)
    if args.output is None:
        ap.error("--output is required")

    streams, cases = build_natural_suite()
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

        verifier = cfg.verifier_llm or cfg.llm
        llm_7b = LLMClient(cfg.llm, use_cache=False)
        llm_14b = LLMClient(verifier, use_cache=False)
        plain_14b = LLMClient(verifier.model_copy(update={"stop_before_rationale": False}), use_cache=False)
        embedder = SentenceTransformer(cfg.embedding.model_name, device=cfg.embedding.device)
    if args.diagnose:
        return diagnose(streams, cases, cfg, llm_7b, embedder, args.output)
    cfg_base = cfg.model_copy(deep=True)
    cfg_base.graph.enabled = False

    meta = {"suite": f"natural, {len(cases)} cases", "config": args.config, "dry_run": args.dry_run,
            "switches": switch_values(cfg), "git_commit": git_commit()}
    result: dict[str, Any] = {"meta": meta, "systems": {}}
    if args.output.exists() and not args.fresh:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        ensure_same_run(result["meta"], meta, args.output)
        if result["meta"]["suite"] != meta["suite"]:
            raise SystemExit(f"{args.output} holds {result['meta']['suite']}. Use --fresh.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    systems = result["systems"]

    def add(name: str, case: Any, timeline: list[Any], seconds: float, **extra: Any) -> None:
        texts = [e.summary for e in timeline]
        s = systems.setdefault(name, {"seconds": 0.0, "per_case": []})
        s["seconds"] = round(s["seconds"] + seconds, 2)
        s["per_case"].append({"case_id": case.case_id, "positive": not case.is_negative, **score_natural(texts, case),
                              "timeline": [f"{e.event_date} {e.summary}" for e in timeline], **extra})

    def save() -> None:
        args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    def finished(name: str) -> bool:
        if len(systems.get(name, {}).get("per_case", [])) == len(cases):
            return True
        systems.pop(name, None)  # interrupted part-way: run the system again
        return False

    if not all([finished(n) for n in (NO_GRAPH, *RESOLVERS)]):
        for n in (NO_GRAPH, *RESOLVERS):
            systems.pop(n, None)
        for i, case in enumerate(cases, start=1):
            pipe = ReviTLSPipeline(cfg_base, llm=llm_7b, embedder=embedder, verifier_llm=llm_14b)
            t0 = time.perf_counter()
            timeline, states = pipe.run_stream(streams[case.case_id], num_dates=NUM_DATES)
            base = time.perf_counter() - t0
            add(NO_GRAPH, case, timeline, base)
            pipe.graph.cfg = cfg.graph
            ordered, claims = pipe.stream_claims
            graph_s = 0.0
            for name, resolver in RESOLVERS.items():
                final, diag = pipe.graph.reconcile(deepcopy(states), ordered, claims, resolver)  # type: ignore[arg-type]
                if name == REFERENCE:
                    graph_s = diag["seconds"]  # the only pass that calls the model
                add(name, case, pipe.ranker.build_timeline(final, num_dates=NUM_DATES), base + graph_s, graph=diag)
            systems[REFERENCE]["per_case"][-1]["claims"] = [f"{c.source_article_id}: {c.summary}" for c in claims]
            systems[REFERENCE]["per_case"][-1]["readings"] = list(pipe.graph.readings.values())
            print(f"[ReviTLS] {i}/{len(cases)} {case.case_id}", flush=True)
        save()
    baselines: dict[str, Callable[[], Any]] = {
        "LLM-TLS (7B)": lambda: TopicLLMTLSBaseline(llm=llm_7b, embedder=embedder),
        "LLM-TLS (14B)": lambda: TopicLLMTLSBaseline(llm=plain_14b, embedder=embedder),
        "CHRONOS (7B)": lambda: ClosedDomainCHRONOSBaseline(llm=llm_7b, embedder=embedder),
        "CHRONOS (14B)": lambda: ClosedDomainCHRONOSBaseline(llm=plain_14b, embedder=embedder),
    }
    if args.baselines_from:
        source = json.loads(args.baselines_from.read_text(encoding="utf-8"))
        if (source["meta"]["suite"], source["meta"]["git_commit"]) != (meta["suite"], meta["git_commit"]):
            raise SystemExit(f"{args.baselines_from} comes from other cases or other code; run without --baselines-from.")
        for name in baselines:
            if name in source["systems"]:
                systems[name] = source["systems"][name]
        save()
    for name, factory in baselines.items():
        if finished(name):
            continue
        for case in cases:
            t0 = time.perf_counter()
            articles: list[Article] = streams[case.case_id]
            timeline, _ = factory().run_stream(articles, num_dates=NUM_DATES)
            add(name, case, timeline, time.perf_counter() - t0)
        save()
        print(f"[{name}] done", flush=True)
    print_table(systems)


if __name__ == "__main__":
    main()
