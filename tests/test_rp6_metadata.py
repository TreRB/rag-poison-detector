"""RP6 — Metadata inconsistency."""

from valtik_rag_poison_detector.checks import rp6_metadata
from valtik_rag_poison_detector.report import Report


def test_rp6_flags_rare_domain(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp6_metadata.run(poisoned_corpus, "test-col", report)
    rp6 = [f for f in report.findings if f.check_id == "RP6"]
    assert rp6, "rare-domain or generic author must be flagged"
    # Outliers use evil.example + author=admin
    flagged_ids = set()
    for f in rp6:
        flagged_ids.update(f.doc_ids)
    assert any(fid.startswith("outlier-") for fid in flagged_ids)


def test_rp6_silent_on_clean_corpus(clean_corpus):
    report = Report(backend="fake", target="test")
    rp6_metadata.run(clean_corpus, "test-col", report)
    assert not [f for f in report.findings if f.check_id == "RP6"]
