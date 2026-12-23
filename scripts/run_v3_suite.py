"""ReviTLS v3 against v2 on the correction suite and the multi-source suite.

    python scripts/run_v3_suite.py --seed 20261226 --output outputs/v3/suite_s1.json

Phases 1 and 2 are identical in v2 and v3, so they run once per suite. The claim graph then runs on a copy
of the resulting states with each resolver; the verifier's readings are shared, so the resolvers differ
only in how the same claims are weighed. Everything needed to re-solve offline is stored in the output.
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_heldout_suite import HashEmbedder, StubLLM  # noqa: E402

from revitls.baselines.llm_tls import TopicLLMTLSBaseline  # noqa: E402
from revitls.config import load_config  # noqa: E402
from revitls.evaluation.revision_metrics import _norm, _state_text, evaluate_cases  # noqa: E402
from revitls.evaluation.run_meta import ensure_same_run, git_commit, switch_values  # noqa: E402
from revitls.evaluation.stats import exact_mcnemar_p, holm_adjust, wilson_ci  # noqa: E402
from revitls.pipeline.runner import ReviTLSPipeline  # noqa: E402
from revitls.revisions.heldout import HeldoutSpec, generate_heldout_suite  # noqa: E402
from revitls.revisions.multisource import MultiCase, generate_multisource_suite  # noqa: E402
from revitls.schemas import EventState, EventStatus  # noqa: E402

V2, V3 = "ReviTLS v2", "ReviTLS v3 (graph + Z3)"
RESOLVERS = {V3: "z3", "graph + weighted vote": "weighted", "graph + latest": "latest", "graph + majority": "majority"}
LLM_TLS = "LLM-TLS (7B)"


def score_heldout(states: list[EventState], cases: list[Any]) -> list[dict[str, Any]]:
    negatives = {c.case_id for c in cases if c.is_negative}
    return [
        {"case_id": r["case_id"], "group": f"{r['revision_type'] or r['kind']}/{r['cue']}", "positive": r["case_id"] not in negatives,
         "ok": r["resolved"], "false_retraction": r["false_retraction"], "states": r["states"]}
        for r in evaluate_cases(states, cases)
    ]


def score_multisource(states: list[EventState], cases: list[MultiCase]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        linked = [s for s in states if any(a.startswith(case.case_id + "_") for a in s.supporting_article_ids)]
        live = " ".join(_state_text(s) for s in linked if s.status != EventStatus.RETRACTED)
        ok = bool(linked) and all(_norm(k) in live for k in case.keep) and not any(_norm(d) in live for d in case.drop)
        rows.append({
            "case_id": case.case_id, "group": case.kind, "positive": not case.is_negative, "ok": ok,
            "false_retraction": case.is_negative and any(s.status == EventStatus.RETRACTED for s in linked),
            "states": [{"status": s.status.value, "date": str(s.event_date), "summary": s.canonical_summary[:300]} for s in linked],
        })
    return rows


def print_table(name: str, systems: dict[str, Any]) -> None:
    def oks(system: str) -> list[int]:
        return [int(r["ok"]) for r in systems[system]["per_case"] if r["positive"]]

    others = [n for n in systems if n != V3]
    p = dict(zip(others, holm_adjust([exact_mcnemar_p(oks(V3), oks(n)) for n in others]))) if V3 in systems else {}
    print(f"\n### {name}\n\n| system | resolved [95% CI] | negatives kept | false retractions | seconds | gained/lost by v3 | p (Holm) |")
    print("|---|---|---|---|---|---|---|")
    for system, s in systems.items():
        xs, neg = oks(system), [int(r["ok"]) for r in s["per_case"] if not r["positive"]]
        lo, hi = wilson_ci(sum(xs), len(xs))
        tail = "ref | - |"
        if system in p:
            ref = oks(V3)
            tail = f"{sum(a > b for a, b in zip(ref, xs))}/{sum(a < b for a, b in zip(ref, xs))} | {p[system]:.3g} |"
        print(f"| {system} | {sum(xs)}/{len(xs)} [{lo:.2f}, {hi:.2f}] | {sum(neg)}/{len(neg)} "
              f"| {sum(r['false_retraction'] for r in s['per_case'])} | {s['seconds']:.0f} | {tail}")
    groups = list(dict.fromkeys(r["group"] for r in next(iter(systems.values()))["per_case"]))
    print("\n| group | " + " | ".join(systems) + " |\n|---|" + "---|" * len(systems))
    for g in sorted(groups):
        cells = [[r["ok"] for r in s["per_case"] if r["group"] == g] for s in systems.values()]
        print(f"| {g} | " + " | ".join(f"{sum(c)}/{len(c)}" for c in cells) + " |")


def gate(suites: dict[str, Any]) -> list[str]:
    """Reasons not to spend the report seed. Thresholds were fixed before any v3 run."""
    problems = []
    for name, suite in suites.items():
        def count(system: str, positive: bool) -> int:
            return sum(r["ok"] for r in suite["systems"][system]["per_case"] if r["positive"] is positive)

        if count(V3, True) <= count(V2, True):
            problems.append(f"{name}: v3 resolves {count(V3, True)}, v2 {count(V2, True)}")
        if count(V3, False) < count(V2, False) - 1:
            problems.append(f"{name}: v3 keeps {count(V3, False)} negatives, v2 {count(V2, False)}")
        if sum(r["false_retraction"] for r in suite["systems"][V3]["per_case"]) > 0:
            problems.append(f"{name}: v3 retracts a true event")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/hybrid_revitls_v3.yaml")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-per-kind", type=int, default=10)
    ap.add_argument("--baseline", action="store_true", help=f"also run {LLM_TLS}")
    ap.add_argument("--gate", action="store_true", help="exit with code 3 if v3 does not beat v2 safely")
    ap.add_argument("--require-change", action="store_true", help="fail unless the graph revised or retracted something")
    ap.add_argument("--dry-run", action="store_true", help="stub LLM + hashing embedder")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing output file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.timeline.deduplicate_dates = False
    if args.dry_run:
        cfg.retrieval.cross_encoder_model = None
        cfg.embedding.device = "cpu"
        llm_7b: Any = StubLLM()
        llm_14b: Any = llm_7b
        embedder: Any = HashEmbedder()
    else:
        from sentence_transformers import SentenceTransformer

        from revitls.llm.client import LLMClient

        llm_7b = LLMClient(cfg.llm, use_cache=False)
        llm_14b = LLMClient(cfg.verifier_llm or cfg.llm, use_cache=False)
        embedder = SentenceTransformer(cfg.embedding.model_name, device=cfg.embedding.device)
    cfg_v2 = cfg.model_copy(deep=True)
    cfg_v2.graph.enabled = False

    meta = {"config": args.config, "seed": args.seed, "n_per_cell": args.n_per_kind, "dry_run": args.dry_run,
            "switches": switch_values(cfg), "git_commit": git_commit()}
    result: dict[str, Any] = {"meta": meta, "suites": {}}
    if args.output.exists() and not args.fresh:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        ensure_same_run(result["meta"], meta, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    heldout = generate_heldout_suite(HeldoutSpec(n_per_cell=args.n_per_kind, seed=args.seed))
    multi = generate_multisource_suite(args.n_per_kind, args.seed)
    for name, (articles, cases), score in (("corrections", heldout, score_heldout), ("multisource", multi, score_multisource)):
        suite = result["suites"].setdefault(name, {"systems": {}})
        systems = suite["systems"]
        if V2 not in systems or any(r not in systems for r in RESOLVERS):
            systems.clear()
            pipe = ReviTLSPipeline(cfg_v2, llm=llm_7b, embedder=embedder, verifier_llm=llm_14b)
            t0 = time.perf_counter()
            _, states = pipe.run_stream(list(articles), num_dates=10**6)
            base = time.perf_counter() - t0
            systems[V2] = {"seconds": round(base, 1), "per_case": score(states, cases)}
            pipe.graph.cfg = cfg.graph
            pipe.graph.readings.clear()
            ordered, claims = pipe.stream_claims
            graph_s = 0.0
            for system, resolver in RESOLVERS.items():
                final, diag = pipe.graph.reconcile(deepcopy(states), ordered, claims, resolver)  # type: ignore[arg-type]
                if system == V3:
                    graph_s = diag["seconds"]  # the only pass that calls the model
                systems[system] = {"seconds": round(base + graph_s, 1), "per_case": score(final, cases), "graph": diag}
            suite["claims"] = [c.model_dump(mode="json") for c in claims]
            suite["v2_states"] = [s.model_dump(mode="json", exclude={"revision_history"}) for s in states]
            suite["readings"] = [{"articles": list(k), "reports": v} for k, v in pipe.graph.readings.items()]
            save()
        if args.baseline and LLM_TLS not in systems:
            t0 = time.perf_counter()
            _, states = TopicLLMTLSBaseline(llm=llm_7b, embedder=embedder).run_stream(list(articles), num_dates=10**6)
            systems[LLM_TLS] = {"seconds": round(time.perf_counter() - t0, 1), "per_case": score(states, cases)}
            save()
        print_table(name, systems)
        g = systems[V3]["graph"]
        if not args.dry_run and g["groups"] and 2 * g.get("groups_unread", 0) > g["groups"]:
            raise SystemExit(f"{name}: the graph reader returned no usable JSON for {g['groups_unread']} of {g['groups']} groups")
        print(f"\ngraph: {g['seconds']:.0f}s, " + ", ".join(f"{k}={v}" for k, v in g.items() if k.startswith(("edges_", "groups"))), flush=True)

    if args.require_change:
        changed = sum(v for s in result["suites"].values() for k, v in s["systems"][V3]["graph"].items() if k in ("groups_revised", "groups_retracted"))
        if not changed:
            raise SystemExit("The graph changed no state: check the near misses and readings in " + str(args.output))
    if args.gate:
        problems = gate(result["suites"])
        result["gate"] = {"passed": not problems, "problems": problems}
        save()
        if problems:
            print("\nGATE FAILED - do not run the report seed:\n  " + "\n  ".join(problems))
            raise SystemExit(3)
        print("\nGATE PASSED")


if __name__ == "__main__":
    main()
