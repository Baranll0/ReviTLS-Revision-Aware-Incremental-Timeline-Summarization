import json

from revitls.evaluation.tls_metrics import load_reference_timelines


def test_empty_references_are_skipped(tmp_path):
    rows = [[], [["2011-01-25 00:00:00", ["Protests begin."]]], []]
    (tmp_path / "timelines.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    refs = load_reference_timelines(tmp_path / "timelines.jsonl")
    assert len(refs) == 1 and refs[0][0][1] == ["Protests begin."]
