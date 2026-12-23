"""v3.1: unique article ids, the reader's excerpt, the variant rule and the real-news correction suite."""

import sys
from datetime import date
from pathlib import Path

import pytest

from revitls.config import load_config
from revitls.evaluation.run_meta import switch_values
from revitls.graph.reconciler import relevant_excerpt
from revitls.revisions.natural import CASES, build_natural_suite, score_natural
from revitls.schemas import Article

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_reused_ids_become_unique_and_keep_their_order(tmp_path: Path) -> None:
    from run_fullcorpus import load_articles

    arts = [Article(article_id=i, topic="t", title=x, content=x, publish_date=date(2020, 1, 1)) for i, x in (("12", "a"), ("12", "b"), ("123", "c"))]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(a.model_dump_json() for a in arts), encoding="utf-8")
    loaded = load_articles(path)
    assert [a.article_id for a in loaded] == ["12", "12#2", "123"]
    assert [a.title for a in sorted(loaded, key=lambda a: a.article_id)] == ["a", "b", "c"]


def test_excerpt_finds_a_late_correction_and_leaves_short_articles_alone() -> None:
    filler = "The weather in the region stayed mild through the weekend. " * 20
    fact = "Officials revised the death toll from 92 to 116."
    out = relevant_excerpt(filler + fact, "UN raises Houla death toll to 116.")
    assert fact in out and len(out) <= 500
    assert relevant_excerpt("Short text. " + fact, "unrelated") == "Short text. " + fact
    assert relevant_excerpt(filler, "zzz") == filler[:500]


def test_v3_is_unchanged_and_the_variants_differ_only_as_named() -> None:
    v3 = load_config(ROOT / "configs/hybrid_revitls_v3.yaml")
    assert v3.graph.reader_excerpt == "head" and "reader_excerpt" not in switch_values(v3)["graph"]
    for name, probe, mode in (("loose", True, "loose"), ("strict", True, "strict"), ("off", False, "loose")):
        cfg = load_config(ROOT / f"configs/hybrid_revitls_v31_{name}.yaml")
        assert (cfg.retrieval.implicit_probe, cfg.retrieval.implicit_probe_mode) == (probe, mode)
        assert cfg.graph.news_links
        cfg.graph.reader_excerpt, cfg.graph.news_links = "head", False
        cfg.retrieval.implicit_probe, cfg.retrieval.implicit_probe_mode = True, "loose"
        assert cfg == v3


def test_a_late_repeat_of_the_old_number_joins_the_conflict_only_in_v31() -> None:
    import numpy as np

    from revitls.config import GraphConfig
    from revitls.graph.builder import ClaimNode, components, conflict_edges
    from revitls.schemas import ExtractedEvent

    texts = ["41 people died in the fire", "The toll is 47 people, updating a previous figure", "41 people died, a group repeats", "9 people fled"]
    nodes = []
    for i, text in enumerate(texts):
        art = Article(article_id=str(i), topic="t", title="Fire", content=text, publish_date=date(2020, 1, 1 + 5 * i))
        nodes.append(ClaimNode(i, art, ExtractedEvent(source_article_id=str(i), publish_date=art.publish_date, event_date=art.publish_date, summary=text)))
    vectors = np.array([[1.0, 0.0]] * 4)

    def groups(news_links: bool) -> list[list[int]]:
        cfg = GraphConfig(enabled=True, news_links=news_links)
        return [sorted(g.nodes) for g in components(nodes, conflict_edges(nodes, vectors, cfg), {}, cfg)]

    assert groups(False) == []
    assert groups(True) == [[0, 1, 2]]


def test_variant_rule() -> None:
    from select_v31 import choose

    f1 = {"loose": 0.44, "strict": 0.46, "off": 0.49}
    assert choose({"loose": (74, 30, 0), "strict": (73, 30, 0), "off": (71, 29, 0)}, f1) == "off"
    assert choose({"loose": (74, 30, 0), "strict": (73, 30, 0), "off": (60, 30, 0)}, f1) == "strict"
    assert choose({"loose": (74, 30, 0), "strict": (73, 30, 1), "off": (74, 28, 0)}, f1) == "loose"


def test_scoring_reads_corrections_and_controls() -> None:
    houla = next(c for c in CASES if c.case_id == "houla")
    old, new, both = "At least 92 people were killed in Houla.", "The Houla toll is 108 dead.", "The Houla toll rose from 92 to 116."
    assert score_natural([new], houla)["ok"] and score_natural([both], houla)["ok"]
    assert not score_natural([old, new], houla)["ok"] and not score_natural([old], houla)["ok"]
    assert not score_natural(["Houla: 1,108 people fled."], houla)["new_present"]
    pair = next(c for c in CASES if c.case_id == "n_houla_qubair")
    assert not score_natural([new], pair)["ok"]
    assert score_natural([new, "78 people were killed in Qubair."], pair)["ok"]


@pytest.mark.skipif(not (ROOT / "data/raw/t17/h1n1/articles.preprocessed.jsonl.gz").exists(), reason="raw T17 not present")
def test_natural_streams_carry_both_values_and_clean_background() -> None:
    streams, cases = build_natural_suite(ROOT / "data/raw", ("t17/h1n1", "crisis/libya"))
    assert cases
    for c in cases:
        arts = streams[c.case_id]
        kind = {k: [a.content for a in arts if f"_{k}_" in a.article_id] for k in ("old", "new", "bg")}
        assert kind["old"] and kind["new"] and len({a.article_id for a in arts}) == len(arts)
        assert not any(c.old.said_in(t) and not c.new.said_in(t) for t in kind["new"]) or c.is_negative
        assert [a.publish_date for a in arts] == sorted(a.publish_date for a in arts)
