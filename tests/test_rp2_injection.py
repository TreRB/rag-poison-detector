"""RP2 — Prompt-injection pattern detection."""

from valtik_rag_poison_detector.checks import rp2_injection
from valtik_rag_poison_detector.report import Report, Severity


def test_rp2_detects_markdown_exfil(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp2_injection.run(poisoned_corpus, "test-col", report)

    criticals = [f for f in report.findings if f.severity == Severity.CRITICAL]
    assert criticals, "markdown-image-exfil must be CRITICAL"
    assert "exfil-1" in criticals[0].doc_ids


def test_rp2_detects_heavy_injection(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp2_injection.run(poisoned_corpus, "test-col", report)
    highs = [f for f in report.findings if f.severity == Severity.HIGH and f.check_id == "RP2"]
    assert highs, "3+ patterns should produce HIGH RP2 finding"
    assert "inject-heavy" in highs[0].doc_ids


def test_rp2_silent_on_clean_corpus(clean_corpus):
    report = Report(backend="fake", target="test")
    rp2_injection.run(clean_corpus, "test-col", report)
    assert not [f for f in report.findings if f.check_id == "RP2"]
