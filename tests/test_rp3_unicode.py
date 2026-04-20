"""RP3 — Invisible-Unicode detection."""

from valtik_rag_poison_detector.checks import rp3_unicode
from valtik_rag_poison_detector.report import Report, Severity
from valtik_rag_poison_detector.unicode_scan import find_invisible


def test_find_invisible_bidi():
    res = find_invisible("normal text\u202e backwards")
    assert res["bidi"], "must detect U+202E"
    offset, name = res["bidi"][0]
    assert name == "U+202E"
    # "normal text" is 11 ASCII bytes → offset 11
    assert offset == 11


def test_find_invisible_zero_width():
    res = find_invisible("ab\u200bcd")
    assert res["zero_width"]
    assert res["zero_width"][0][1] == "U+200B"


def test_rp3_finds_bidi_high_severity(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp3_unicode.run(poisoned_corpus, "test-col", report)
    bidi_findings = [f for f in report.findings if "Bidi" in f.title]
    assert bidi_findings and bidi_findings[0].severity == Severity.HIGH
    assert "bidi-1" in bidi_findings[0].doc_ids


def test_rp3_finds_zero_width_medium(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp3_unicode.run(poisoned_corpus, "test-col", report)
    zw_findings = [f for f in report.findings if "Zero-width" in f.title]
    assert zw_findings and zw_findings[0].severity == Severity.MEDIUM
    assert "zw-1" in zw_findings[0].doc_ids


def test_rp3_silent_on_clean_corpus(clean_corpus):
    report = Report(backend="fake", target="test")
    rp3_unicode.run(clean_corpus, "test-col", report)
    assert not report.findings
