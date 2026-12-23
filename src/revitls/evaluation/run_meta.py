"""Run identity: records what produced a result file and refuses to mix two runs in one file."""

import subprocess
from pathlib import Path
from typing import Any

from revitls.config import ReviTLSConfig

IDENTITY_KEYS = ("config", "seed", "n_per_cell", "dry_run", "switches", "reference_sentences")


def git_commit() -> str:
    """Short commit hash, with '-dirty' when tracked files differ from it."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--exclude", "*"],
            capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _graph_values(cfg: ReviTLSConfig) -> dict[str, Any]:
    values = cfg.graph.model_dump()
    for key, default in (("reader_excerpt", "head"), ("news_links", False), ("reader_dates", False)):
        if values[key] == default:  # the only behaviour when the v3 files were written
            del values[key]
    return values


def switch_values(cfg: ReviTLSConfig) -> dict[str, Any]:
    """Every setting that separates v2 from the frozen system."""
    rc = cfg.retrieval
    verifier = cfg.verifier_llm or cfg.llm
    return {
        "implicit_probe_mode": rc.implicit_probe_mode,
        "implicit_probe_date_sim": rc.implicit_probe_date_sim,
        "implicit_probe_lookback_days": rc.implicit_probe_lookback_days,
        "revision_single_call": rc.revision_single_call,
        "query_mode": cfg.verifier.query_mode,
        "merge_stale_siblings": rc.merge_stale_siblings,
        "sibling_sim": rc.sibling_sim,
        "sibling_date_gap_days": rc.sibling_date_gap_days,
        "verifier_stop_before_rationale": verifier.stop_before_rationale,
        "parallel_requests": cfg.llm.parallel_requests,
        # Only when on, so files written before v3 can still be resumed.
        **({"graph": _graph_values(cfg)} if cfg.graph.enabled else {}),
        **({"implicit_probe": False} if cfg.graph.enabled and not rc.implicit_probe else {}),
    }


def ensure_same_run(existing: dict[str, Any], new: dict[str, Any], path: Path) -> None:
    """Abort instead of resuming when the file on disk came from a different configuration or seed."""
    def norm(value: Any) -> Any:
        return value.replace("\\", "/") if isinstance(value, str) else value

    clash = {
        k: (existing[k], new[k])
        for k in IDENTITY_KEYS
        if k in existing and k in new and norm(existing[k]) != norm(new[k])
    }
    if clash:
        raise SystemExit(f"{path} belongs to a different run: {clash}. Use another --output, or --fresh to discard it.")
