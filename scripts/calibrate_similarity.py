"""Check the two v2 cosine thresholds with the real embedder. No LLM is called; takes about a minute.

    python scripts/calibrate_similarity.py --seed 20261224

Article bodies stand in for extracted summaries, so treat the numbers as a guide, not a tuned optimum.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from revitls.config import load_config  # noqa: E402
from revitls.revisions.heldout import HeldoutSpec, generate_heldout_suite  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/hybrid_revitls_v2.yaml")
    ap.add_argument("--seed", type=int, default=20261224, help="use the tuning seed, never the reporting seed")
    ap.add_argument("--dry-run", action="store_true", help="hashing embedder, numbers are meaningless")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        from run_heldout_suite import HashEmbedder

        embedder: Any = HashEmbedder()
    else:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(cfg.embedding.model_name, device=cfg.embedding.device)

    articles, cases = generate_heldout_suite(HeldoutSpec(seed=args.seed))
    vectors = dict(zip([a.article_id for a in articles], embedder.encode([a.content for a in articles], normalize_embeddings=True)))
    pairs: dict[str, list[float]] = {}

    def add(name: str, a: str, b: str) -> None:
        pairs.setdefault(name, []).append(float(np.dot(vectors[a], vectors[b])))

    for case in cases:
        cid = case.case_id
        for k in (1, 2):
            if f"{cid}_init_{k}" in vectors:
                add("repeat vs original (should merge)", f"{cid}_init_0", f"{cid}_init_{k}")
        if not case.is_negative:
            add(f"correction vs original, {case.revision_type} {case.cue}", f"{cid}_init_0", f"{cid}_rev")
        for k in (0, 1):
            add("other news from same place vs original (must not merge)", f"{cid}_init_0", f"bg_{cid}_{k}")

    rc = cfg.retrieval
    print(f"probe_sim={rc.implicit_probe_sim}  probe_date_sim={rc.implicit_probe_date_sim}  sibling_sim={rc.sibling_sim}\n")
    print(f"| pair | n | min | 10% | median | 90% | max | >= {rc.implicit_probe_sim} | >= {rc.implicit_probe_date_sim} | >= {rc.sibling_sim} |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, values in sorted(pairs.items()):
        v = np.array(values)
        quantiles = " | ".join(f"{q:.2f}" for q in np.quantile(v, [0, 0.1, 0.5, 0.9, 1]))
        shares = " | ".join(f"{(v >= t).mean():.0%}" for t in (rc.implicit_probe_sim, rc.implicit_probe_date_sim, rc.sibling_sim))
        print(f"| {name} | {len(v)} | {quantiles} | {shares} |")


if __name__ == "__main__":
    main()
