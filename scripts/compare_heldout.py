"""Compare held-out result files of different configurations, case by case, on the same seed.

    python scripts/compare_heldout.py outputs/v2/heldout_s1_frozen.json outputs/v2/heldout_s1_v2.json [...]

The first file is the reference. Every file must share seed, suite size and case ids.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revitls.evaluation.stats import exact_mcnemar_p, holm_adjust  # noqa: E402

SYSTEM = "ReviTLS (full)"
POSITIVE = {"revision", "retraction"}


def load(path: Path, system: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if system not in data["systems"]:
        raise SystemExit(f"{path}: system {system!r} missing (has {sorted(data['systems'])})")
    return {"meta": data["meta"], **data["systems"][system]}


def compare(ref: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    for key in ("seed", "n_per_cell", "dry_run"):
        if ref["meta"][key] != other["meta"][key]:
            raise SystemExit(f"Not comparable: {key} is {ref['meta'][key]} vs {other['meta'][key]}")
    a = {r["case_id"]: r for r in ref["per_case"]}
    b = {r["case_id"]: r for r in other["per_case"]}
    if a.keys() != b.keys():
        raise SystemExit("Not comparable: case ids differ")
    pos = [c for c in a if a[c]["kind"] in POSITIVE]
    return {
        "gained": sum(b[c]["resolved"] and not a[c]["resolved"] for c in pos),
        "lost": sum(a[c]["resolved"] and not b[c]["resolved"] for c in pos),
        "p": exact_mcnemar_p([int(a[c]["resolved"]) for c in pos], [int(b[c]["resolved"]) for c in pos]),
        "speedup": ref["seconds"] / other["seconds"] if other["seconds"] else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--system", default=SYSTEM)
    args = ap.parse_args()

    runs = [load(f, args.system) for f in args.files]
    cmp = [compare(runs[0], r) for r in runs[1:]]
    holm = holm_adjust([c["p"] for c in cmp])
    print(f"seed {runs[0]['meta']['seed']}, system {args.system}; reference = {args.files[0].name}\n")
    print("| file | positives | negatives | false retr. | seconds | speed-up | 14B calls | 14B s | probe | merged | gained/lost | p (Holm) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, (path, run) in enumerate(zip(args.files, runs)):
        s, d = run["summary"], run["diagnostics"]
        v = (run.get("llm_stats") or {}).get("verifier") or {}
        tail = "ref | - | " if i == 0 else f"{cmp[i - 1]['gained']}/{cmp[i - 1]['lost']} | {holm[i - 1]:.3f} |"
        print(
            f"| {path.stem} | {s['positive_resolved']['k']}/{s['positive_resolved']['n']} "
            f"| {s['negative_pass']['k']}/{s['negative_pass']['n']} | {s['negative_false_retraction']['k']} "
            f"| {run['seconds']:.0f} | {1.0 if i == 0 else cmp[i - 1]['speedup']:.2f}x "
            f"| {v.get('calls', '-')} | {round(v['seconds']) if 'seconds' in v else '-'} "
            f"| {d.get('rho_struct_probe_hits')} | {d.get('stale_siblings_merged')} | {tail}"
        )
    print("\nResolved per group:\n")
    print("| group | " + " | ".join(p.stem for p in args.files) + " |")
    print("|---|" + "---|" * len(runs))
    for group in runs[0]["summary"]["by_group_resolved"]:
        cells = [r["summary"]["by_group_resolved"][group] for r in runs]
        print(f"| {group} | " + " | ".join(f"{c['k']}/{c['n']}" for c in cells) + " |")


if __name__ == "__main__":
    main()
