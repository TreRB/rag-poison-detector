"""Report rendering + JSON roundtrip."""

import json

from valtik_rag_poison_detector.report import CollectionStats, Finding, Report, Severity


def test_severity_rank_order():
    assert Severity.CRITICAL.rank > Severity.HIGH.rank > Severity.MEDIUM.rank
    assert Severity.MEDIUM.rank > Severity.LOW.rank > Severity.INFO.rank


def test_report_json_roundtrip():
    r = Report(backend="fake", target="local")
    r.collections.append(CollectionStats(name="c1", sampled=5))
    r.add(
        Finding(
            check_id="RP2",
            severity=Severity.CRITICAL,
            title="test",
            collection="c1",
            doc_ids=["d1"],
        )
    )
    data = json.loads(r.to_json())
    assert data["backend"] == "fake"
    assert data["findings"][0]["severity"] == "critical"
    assert data["summary"]["critical"] == 1


def test_report_text_render_empty():
    r = Report(backend="fake", target="local")
    r.collections.append(CollectionStats(name="c1", sampled=0))
    txt = r.render_text()
    assert "Findings (0)" in txt
    assert "no issues detected" in txt


def test_max_severity():
    r = Report(backend="fake", target="local")
    assert r.max_severity() is None
    r.add(Finding(check_id="RP1", severity=Severity.LOW, title="a"))
    r.add(Finding(check_id="RP2", severity=Severity.CRITICAL, title="b"))
    assert r.max_severity() == Severity.CRITICAL
