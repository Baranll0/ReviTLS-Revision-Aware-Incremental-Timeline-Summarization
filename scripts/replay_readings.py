"""Recompute a run_fast.py result from the model answers stored in it; no model is needed.

    python scripts/replay_readings.py --suite natural --config configs/revitls_fast_v41.yaml

Valid only while prompts and conflict groups are unchanged: a different number of groups stops the script. With the
config of the stored run every timeline must come out identical. Numbers obtained with another config on cases that
were inspected to design it are development results, not evidence. For t17 and crisis, data/processed must exist.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_fast import MAIN, SMALL, VARIANTS, load_cases, print_cases  # noqa: E402

from revitls.config import load_config  # noqa: E402
from revitls.fast.pipeline import FastReviTLS  # noqa: E402


class Recorded:
    """Hands out the stored answers of one case in the order in which its groups were read."""

    def __init__(self, readings: list[Any]) -> None:
        self.readings, self.used = readings, 0

    def complete_json_safe(self, *_: Any) -> dict[str, Any]:
        self.used += 1
        return {"reports": self.readings[self.used - 1]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, choices=["chains", "multisource", "natural", "t17", "crisis"])
    ap.add_argument("--config", default="configs/revitls_fast_v41.yaml")
    ap.add_argument("--stored", type=Path, help="default: outputs/v4/<suite>.json")
    ap.add_argument("--reader", choices=["14b", "7b"], default="14b")
    args = ap.parse_args()
    stored = json.loads((args.stored or Path(f"outputs/v4/{args.suite}.json")).read_text(encoding="utf-8"))
    cfg = load_config(args.config)
    source = MAIN if args.reader == "14b" else SMALL
    variants = {MAIN: "z3", **VARIANTS} if args.reader == "14b" else {SMALL: "z3"}
    old = {name: {r["case_id"]: r for r in stored["systems"][name]} for name in variants}
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in variants}
    same = 0
    for case_id, positive, articles, length, score in load_cases(args.suite, stored["meta"]["seed"]):
        answers = Recorded(old[source][case_id]["readings"])
        fast = FastReviTLS(cfg, answers, answers)
        fast.prepare(articles, length)
        if len(fast.groups) != len(answers.readings):
            raise SystemExit(f"{case_id}: {len(fast.groups)} groups, {len(answers.readings)} stored answers. Run the models instead.")
        for name, resolver in variants.items():
            entries, _ = fast.finish(resolver)  # type: ignore[arg-type]
            timeline = [f"{e.event_date} {e.summary}" for e in entries]
            before = old[name][case_id]
            same += timeline == before["timeline"]
            rows[name].append(before if timeline == before["timeline"] else {**before, **score(entries), "timeline": timeline})
    print(f"identical timelines {same}/{sum(map(len, rows.values()))}")
    if args.suite in ("t17", "crisis"):
        for name, rs in rows.items():
            print(f"{name:24}", *(f"{m} {sum(r[m] for r in rs) / len(rs):.4f}" for m in ("date_f1", "concat_r1", "ar1")))
    else:
        print_cases(rows)


if __name__ == "__main__":
    main()
