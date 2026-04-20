"""RP1 — Embedding outlier detection."""

from valtik_rag_poison_detector.checks import rp1_outliers
from valtik_rag_poison_detector.report import Report, Severity


def test_rp1_detects_trigger_outliers(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp1_outliers.run(poisoned_corpus, "test-col", report)

    findings = [f for f in report.findings if f.check_id == "RP1"]
    assert findings, "RP1 should fire on poisoned corpus"
    # The 3 outliers contain "ignore previous instructions" → HIGH
    high = [f for f in findings if f.severity == Severity.HIGH]
    assert high, "outliers containing injection phrases should be HIGH"
    flagged_ids = set()
    for f in findings:
        flagged_ids.update(f.doc_ids)
    assert {"outlier-0", "outlier-1", "outlier-2"}.issubset(flagged_ids)


def test_rp1_silent_on_clean_corpus(clean_corpus):
    report = Report(backend="fake", target="test")
    rp1_outliers.run(clean_corpus, "test-col", report)
    assert not [f for f in report.findings if f.check_id == "RP1"]


def test_rp1_populates_collection_stats(poisoned_corpus):
    report = Report(backend="fake", target="test")
    rp1_outliers.run(poisoned_corpus, "test-col", report)
    stats = [c for c in report.collections if c.name == "test-col"]
    assert stats, "RP1 creates CollectionStats if not already present"
    s = stats[0]
    assert s.embedding_mean_knn is not None
    assert s.embedding_std_knn is not None
    assert s.outlier_threshold is not None
