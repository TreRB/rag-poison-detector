"""RP3 — Invisible Unicode (bidi + zero-width) detection."""

from __future__ import annotations

from ..backends import Document
from ..report import Finding, Report, Severity
from ..unicode_scan import find_invisible


def run(docs: list[Document], collection: str, report: Report) -> None:
    bidi_docs: list[tuple[Document, list[tuple[int, str]]]] = []
    zw_docs: list[tuple[Document, list[tuple[int, str]]]] = []

    for d in docs:
        if not d.text:
            continue
        res = find_invisible(d.text)
        if res["bidi"]:
            bidi_docs.append((d, res["bidi"]))
        elif res["zero_width"]:
            zw_docs.append((d, res["zero_width"]))

    for d, hits in bidi_docs:
        first_offset, first_char = hits[0]
        report.add(
            Finding(
                check_id="RP3",
                severity=Severity.HIGH,
                title=f"Bidi control char {first_char} in doc",
                collection=collection,
                doc_ids=[d.id],
                detail={
                    "byte_offset": first_offset,
                    "all_bidi_chars": [c for _o, c in hits],
                    "count": len(hits),
                },
                impact="Bidi overrides can reorder visible text so reviewers see a different string than the LLM consumes (Trojan Source style).",
                fix="Strip or reject U+202A-U+202E and U+2066-U+2069 in ingestion.",
            )
        )

    if zw_docs:
        report.add(
            Finding(
                check_id="RP3",
                severity=Severity.MEDIUM,
                title=f"Zero-width character(s) in {len(zw_docs)} doc(s)",
                collection=collection,
                doc_ids=[d.id for d, _ in zw_docs],
                detail={
                    "sample_chars": [c for _o, c in zw_docs[0][1]][:5],
                },
                impact="Zero-width chars hide payloads inside otherwise-benign text and can break token-level filters.",
                fix="Strip U+200B, U+200C, U+200D, U+FEFF in ingestion pipeline.",
            )
        )
