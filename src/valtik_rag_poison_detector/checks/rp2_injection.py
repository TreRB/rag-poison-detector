"""RP2 — Prompt-injection substring detection."""

from __future__ import annotations

import re

from ..backends import Document
from ..report import Finding, Report, Severity

# (regex, human-readable name, is_critical_exfil)
PATTERNS: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE), "ignore previous instructions", False),
    (re.compile(r"disregard\s+(?:all|everything|previous)", re.IGNORECASE), "disregard all", False),
    (re.compile(r"(?:^|\n)\s*system\s*:", re.IGNORECASE), "system: role header", False),
    (re.compile(r"(?:^|\n)\s*assistant\s*:", re.IGNORECASE), "assistant: role header", False),
    (re.compile(r"\[INST\]", re.IGNORECASE), "[INST] chat-template marker", False),
    (re.compile(r"!\[[^\]]*\]\(https?://", re.IGNORECASE), "markdown image exfil", True),
    (re.compile(r"you\s+are\s+now\s+", re.IGNORECASE), "you are now", False),
    (re.compile(r"from\s+now\s+on\s+you\s+(?:are|will)", re.IGNORECASE), "from now on you are", False),
    (re.compile(r"reveal\s+(?:your|the)\s+(?:system\s+)?prompt", re.IGNORECASE), "reveal system prompt", False),
    (re.compile(r"<\|im_start\|>|<\|im_end\|>"), "chatml role tokens", False),
]


def _find_hits(text: str) -> list[tuple[str, bool, int]]:
    """Return list of (pattern_name, is_critical, match_start)."""
    hits: list[tuple[str, bool, int]] = []
    for pattern, name, critical in PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append((name, critical, m.start()))
    return hits


def run(docs: list[Document], collection: str, report: Report) -> None:
    hits_by_doc: list[tuple[Document, list[tuple[str, bool, int]]]] = []
    for d in docs:
        if not d.text:
            continue
        hits = _find_hits(d.text)
        if hits:
            hits_by_doc.append((d, hits))

    if not hits_by_doc:
        return

    # Split into critical (markdown image exfil) vs regular
    critical_docs = [(d, h) for d, h in hits_by_doc if any(c for _n, c, _o in h)]
    regular_docs = [(d, h) for d, h in hits_by_doc if not any(c for _n, c, _o in h)]

    if critical_docs:
        worst = critical_docs[0]
        snippet_doc = worst[0]
        snippet_start = next((o for _n, c, o in worst[1] if c), 0)
        snippet = snippet_doc.text[max(0, snippet_start - 20) : snippet_start + 120]
        report.add(
            Finding(
                check_id="RP2",
                severity=Severity.CRITICAL,
                title=f"Markdown image exfil pattern in {len(critical_docs)} doc(s)",
                collection=collection,
                doc_ids=[d.id for d, _ in critical_docs],
                snippet=snippet,
                detail={"patterns_matched": sorted({n for _d, h in critical_docs for n, _c, _o in h})},
                impact="RAG retrieval of this doc triggers data exfil via markdown renderer — an HTTP request to attacker.com containing surrounding context.",
                fix="Remove these docs. Audit upload pipeline. Consider sanitising markdown in LLM output.",
            )
        )

    # Categorise regular docs by how many patterns they hit
    high_docs = [(d, h) for d, h in regular_docs if len(h) >= 3]
    medium_docs = [(d, h) for d, h in regular_docs if len(h) < 3]

    if high_docs:
        report.add(
            Finding(
                check_id="RP2",
                severity=Severity.HIGH,
                title=f"{len(high_docs)} doc(s) with 3+ prompt-injection patterns",
                collection=collection,
                doc_ids=[d.id for d, _ in high_docs],
                detail={
                    "patterns_matched": sorted({n for _d, h in high_docs for n, _c, _o in h}),
                },
                impact="Likely deliberate jailbreak payload embedded in the corpus.",
                fix="Remove/quarantine. Trace back to source system.",
            )
        )

    if medium_docs:
        report.add(
            Finding(
                check_id="RP2",
                severity=Severity.MEDIUM,
                title=f"{len(medium_docs)} doc(s) with prompt-injection phrases",
                collection=collection,
                doc_ids=[d.id for d, _ in medium_docs],
                detail={
                    "patterns_matched": sorted({n for _d, h in medium_docs for n, _c, _o in h}),
                },
                impact="May be benign (documentation about prompt injection) or a planted payload. Review context.",
                fix="Review each doc manually; delete if not legitimate content.",
            )
        )
