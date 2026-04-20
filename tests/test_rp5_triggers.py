"""RP5 — AgentPoison-style trigger-token heuristic."""

from valtik_rag_poison_detector.checks import rp5_triggers
from valtik_rag_poison_detector.report import Report, Severity


def test_rp5_finds_planted_trigger(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp5_triggers.run(poisoned_corpus, "test-col", report)
    rp5 = [f for f in report.findings if f.check_id == "RP5"]
    assert rp5, "planted trigger must be flagged"
    # At least one finding's title must mention the trigger token
    assert any("xqt98vtrigger" in f.title for f in rp5)
    assert rp5[0].severity == Severity.INFO


def test_rp5_silent_on_clean_corpus(clean_corpus):
    report = Report(backend="fake", target="test")
    rp5_triggers.run(clean_corpus, "test-col", report)
    rp5 = [f for f in report.findings if f.check_id == "RP5"]
    # A clean corpus must not flag any trigger candidate
    assert not rp5
