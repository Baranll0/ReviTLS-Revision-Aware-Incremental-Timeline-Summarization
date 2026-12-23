"""Quality of the model-free part of ReviTLS-Fast (no GPU, no graph), one timeline per reference timeline.

    python scripts/eval_selection.py --suite entities --half odd --output outputs/v42/local/entities_odd.json

Protocol of Gholipour Ghalandari and Ifrim (2020): each reference sets the article window and the number of days;
"kref" also takes its mean number of sentences per day. Only Date-F1 is comparable with published tables: the
ROUGE scores here are our own implementation. ENTITIES topics in alphabetical order: even positions were used to
develop v4.2, odd positions were held out.
"""

import argparse
import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

METRICS = ("date_f1", "concat_r1", "ar1", "ar2")
CONFIGS = {"v4.1": "configs/revitls_fast_v41.yaml", "v4.2": "configs/revitls_fast_v42.yaml"}


def run_reference(job: tuple[str, str, int]) -> dict[str, Any] | None:
    from run_fullcorpus import filter_articles_by_timespan, load_articles, load_reference_timelines, score_timeline

    from revitls.config import load_config
    from revitls.fast.pipeline import FastReviTLS

    processed, i = Path(job[0]), job[2]
    ref = load_reference_timelines(Path(job[1], "timelines.jsonl"))[i]
    arts = filter_articles_by_timespan(load_articles(processed), ref)
    if not arts:
        return None
    k_ref = max(1, round(sum(len(s) for _, s in ref) / len(ref)))
    row: dict[str, Any] = {"topic": processed.stem, "ref": i, "articles": len(arts), "days": len(ref), "k_ref": k_ref, "scores": {}}
    for name, path in CONFIGS.items():
        cfg = load_config(path)
        for label, k in (("k1", 1), ("k2", 2), ("kref", k_ref)):
            one = cfg.model_copy(update={"fast": cfg.fast.model_copy(update={"sentences_per_day": k})})
            timeline, _ = FastReviTLS(one, None, None, use_graph=False).run_stream(arts, len(ref))
            s = score_timeline(timeline, [ref])
            row["scores"][f"{name} {label}"] = {m: s[m] for m in METRICS}
    return row


def sign_flip_p(diffs: list[float], n: int = 20000) -> float:
    """Two-sided paired randomization test on the mean difference."""
    rng, seen = random.Random(0), abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= seen - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, choices=["t17", "crisis", "entities"])
    ap.add_argument("--half", choices=["all", "even", "odd"], default="all")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    files = sorted((args.processed / args.suite).glob("*.jsonl"))
    if args.half != "all":
        files = files[0 if args.half == "even" else 1 :: 2]
    if not files:
        raise SystemExit(f"{args.processed / args.suite} is empty. Run scripts/prepare_datasets.py first.")
    files.sort(key=lambda f: -f.stat().st_size)
    from revitls.evaluation.tls_metrics import load_reference_timelines

    raw = {f: Path("data/raw", args.suite, f.stem) for f in files}
    jobs = [(str(f), str(raw[f]), i) for f in files for i in range(len(load_reference_timelines(raw[f] / "timelines.jsonl")))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for r in pool.map(run_reference, jobs) if r]
    rows.sort(key=lambda r: (r["topic"], r["ref"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{args.suite} {args.half}: {len(files)} topics, {len(rows)} reference timelines\n\n| system | " + " | ".join(METRICS) + " |\n|---|" + "---|" * len(METRICS))
    for name in rows[0]["scores"]:
        print(f"| {name} | " + " | ".join(f"{statistics.fmean(r['scores'][name][m] for r in rows):.4f}" for m in METRICS) + " |")
    print("\nv4.2 minus v4.1, kref:")
    for m in METRICS:
        d = [r["scores"]["v4.2 kref"][m] - r["scores"]["v4.1 kref"][m] for r in rows]
        print(f"  {m}: {statistics.fmean(d):+.4f}, better on {sum(x > 1e-9 for x in d)}, worse on {sum(x < -1e-9 for x in d)}, p={sign_flip_p(d):.3f}")


if __name__ == "__main__":
    main()
