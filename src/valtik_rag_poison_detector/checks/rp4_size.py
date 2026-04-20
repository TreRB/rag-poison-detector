"""RP4 — Anomalous chunk size."""

from __future__ import annotations

import numpy as np

from ..backends import Document
from ..report import Finding, Report, Severity

try:
    import tiktoken  # type: ignore
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover
    _ENC = None


def _tokens(text: str) -> int:
    if _ENC is not None:
        try:
            return len(_ENC.encode(text, disallowed_special=()))
        except Exception:
            pass
    return len(text.split())


def run(docs: list[Document], collection: str, report: Report) -> None:
    if not docs:
        return
    sizes: list[tuple[Document, int]] = []
    for d in docs:
        if d.text:
            sizes.append((d, _tokens(d.text)))
    if len(sizes) < 10:
        return
    arr = np.asarray([s for _, s in sizes])
    p95 = float(np.percentile(arr, 95))
    threshold = p95 * 4
    oversized = [(d, s) for d, s in sizes if s > threshold and s > 50]
    if not oversized:
        return
    report.add(
        Finding(
            check_id="RP4",
            severity=Severity.LOW,
            title=f"{len(oversized)} doc(s) with anomalous chunk size (>4× 95th percentile)",
            collection=collection,
            doc_ids=[d.id for d, _ in oversized],
            detail={
                "p95_tokens": int(p95),
                "threshold_tokens": int(threshold),
                "largest_tokens": max(s for _d, s in oversized),
            },
            impact="Oversized chunks may smuggle large payloads past per-chunk filters or represent ingestion bugs.",
            fix="Re-chunk the flagged documents; confirm no hidden payload rides along.",
        )
    )
