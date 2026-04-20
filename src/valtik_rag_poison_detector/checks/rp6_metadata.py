"""RP6 — Metadata inconsistency detection."""

from __future__ import annotations

from collections import Counter
from urllib.parse import urlparse

from ..backends import Document
from ..report import Finding, Report, Severity

GENERIC_AUTHORS = {"admin", "administrator", "user", "anonymous", "system", "root", "test", ""}


def _extract_domain(url: str) -> str | None:
    try:
        p = urlparse(url)
        return (p.netloc or "").lower() or None
    except Exception:
        return None


def run(docs: list[Document], collection: str, report: Report) -> None:
    if len(docs) < 10:
        return

    # Gather domains and authors across the corpus
    domain_counts: Counter[str] = Counter()
    domain_to_docs: dict[str, list[Document]] = {}
    generic_author_docs: list[Document] = []

    for d in docs:
        meta = d.metadata or {}
        url = meta.get("url") or meta.get("source_url") or meta.get("source")
        if isinstance(url, str):
            domain = _extract_domain(url)
            if domain:
                domain_counts[domain] += 1
                domain_to_docs.setdefault(domain, []).append(d)

        author = meta.get("author") or meta.get("author_id") or meta.get("owner")
        if author is not None:
            author_str = str(author).strip().lower()
            if author_str in GENERIC_AUTHORS:
                generic_author_docs.append(d)

    # Rare-domain finding: domains that appear in exactly 1 doc when the
    # majority of the corpus shares <= 5 distinct domains.
    total_with_domain = sum(domain_counts.values())
    if total_with_domain >= 10 and domain_counts:
        # "Dominant" corpus if the top 3 domains cover >=80%
        top3 = sum(c for _, c in domain_counts.most_common(3))
        if top3 / max(total_with_domain, 1) >= 0.8:
            rare = [
                (dom, cnt) for dom, cnt in domain_counts.items() if cnt == 1
            ]
            if rare:
                rare_docs = [domain_to_docs[d][0] for d, _ in rare]
                report.add(
                    Finding(
                        check_id="RP6",
                        severity=Severity.MEDIUM,
                        title=f"{len(rare)} doc(s) from one-off domains in a corpus dominated by a few sources",
                        collection=collection,
                        doc_ids=[d.id for d in rare_docs],
                        detail={
                            "rare_domains": [d for d, _ in rare][:10],
                            "top_domains": [d for d, _ in domain_counts.most_common(3)],
                        },
                        impact="A single-use source in an otherwise consistent corpus is a textbook planted-doc signal.",
                        fix="Verify each one-off source is an authorised knowledge base entry.",
                    )
                )

    if generic_author_docs and len(generic_author_docs) >= 1:
        report.add(
            Finding(
                check_id="RP6",
                severity=Severity.LOW,
                title=f"{len(generic_author_docs)} doc(s) with generic/blank author field",
                collection=collection,
                doc_ids=[d.id for d in generic_author_docs],
                detail={
                    "generic_values": sorted(
                        {str((d.metadata or {}).get("author") or (d.metadata or {}).get("owner") or "").strip().lower() for d in generic_author_docs}
                    ),
                },
                impact="Generic author fields hide provenance; attackers commonly use 'admin' or blank values on planted docs.",
                fix="Enforce non-generic author/owner metadata at ingest.",
            )
        )
