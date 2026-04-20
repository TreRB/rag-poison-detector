"""RP4 — Anomalous chunk size."""

from valtik_rag_poison_detector.checks import rp4_size
from valtik_rag_poison_detector.report import Report, Severity


def test_rp4_flags_giant_chunk(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp4_size.run(poisoned_corpus, "test-col", report)
    rp4 = [f for f in report.findings if f.check_id == "RP4"]
    assert rp4, "Giant chunk must be flagged"
    assert rp4[0].severity == Severity.LOW
    assert "giant-1" in rp4[0].doc_ids


def test_rp4_silent_on_clean_corpus(clean_corpus):
    report = Report(backend="fake", target="test")
    rp4_size.run(clean_corpus, "test-col", report)
    assert not [f for f in report.findings if f.check_id == "RP4"]
