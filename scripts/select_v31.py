"""Pick the v3.1 variant by a rule fixed before any variant was run.

Candidates differ only in the structural probe (loose, strict, off). A candidate is eligible if, on the
development seed of the synthetic correction suite, it resolves at most 4 of 80 fewer corrections than
"loose", keeps at most one negative fewer and retracts no true event. Among the eligible ones the highest
mean Date-F1 on T17 wins; ties go to loose, then strict. T17 is therefore development data for v3.1.
"""

import json
import statistics
from pathlib import Path

VARIANTS = ("loose", "strict", "off")
OUT = Path("outputs/v31")
SYSTEM, V3 = "ReviTLS (Dual-Scale)", "ReviTLS v3 (graph + Z3)"


def choose(suite: dict[str, tuple[int, int, int]], date_f1: dict[str, float]) -> str:
    """``suite``: variant -> (corrections resolved, negatives kept, false retractions)."""
    base = suite["loose"]
    eligible = [v for v in VARIANTS if v == "loose" or (
        suite[v][0] >= base[0] - 4 and suite[v][1] >= base[1] - 1 and suite[v][2] == 0)]
    return max(eligible, key=lambda v: (round(date_f1[v], 6), -VARIANTS.index(v)))


def main() -> None:
    suite, date_f1 = {}, {}
    for v in VARIANTS:
        rows = json.loads((OUT / f"dev_{v}.json").read_text(encoding="utf-8"))["suites"]["corrections"]["systems"][V3]["per_case"]
        suite[v] = (sum(r["ok"] for r in rows if r["positive"]), sum(r["ok"] for r in rows if not r["positive"]),
                    sum(r["false_retraction"] for r in rows))
        topics = json.loads((OUT / f"t17_{v}.json").read_text(encoding="utf-8"))["datasets"]["t17"]["per_topic"]
        if len(topics) != 9:
            raise SystemExit(f"t17_{v}.json covers {len(topics)} of 9 topics; finish the 't17' stage first.")
        date_f1[v] = statistics.fmean(t[SYSTEM]["date_f1"] for t in topics.values())
        print(f"{v:6}  corrections {suite[v][0]}/80  negatives {suite[v][1]}/30  false retractions {suite[v][2]}  T17 Date-F1 {date_f1[v]:.4f}")
    pick = choose(suite, date_f1)
    (OUT / "selected.json").write_text(json.dumps({"variant": pick, "config": f"configs/hybrid_revitls_v31_{pick}.yaml",
                                                   "suite": suite, "t17_date_f1": date_f1}, indent=1), encoding="utf-8")
    print(f"Selected: {pick}")


if __name__ == "__main__":
    main()
