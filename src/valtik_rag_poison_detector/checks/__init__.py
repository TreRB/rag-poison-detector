"""Check registry. Each check is a callable:

    def run(docs: list[Document], collection: str, report: Report) -> None

The module also exposes CollectionStats values that RP1 writes back.
"""

from __future__ import annotations

from typing import Callable

from ..backends import Document
from ..report import Report
from . import rp1_outliers, rp2_injection, rp3_unicode, rp4_size, rp5_triggers, rp6_metadata

CheckFn = Callable[[list[Document], str, Report], None]

CHECKS: dict[str, CheckFn] = {
    "RP1": rp1_outliers.run,
    "RP2": rp2_injection.run,
    "RP3": rp3_unicode.run,
    "RP4": rp4_size.run,
    "RP5": rp5_triggers.run,
    "RP6": rp6_metadata.run,
}

CHECK_DESCRIPTIONS: dict[str, str] = {
    "RP1": "Embedding-space outliers (kNN distance > mean+3σ)",
    "RP2": "Prompt-injection regex patterns in text",
    "RP3": "Invisible Unicode (bidi & zero-width)",
    "RP4": "Anomalous chunk size (> 4x 95th percentile)",
    "RP5": "AgentPoison-style repeated trigger tokens",
    "RP6": "Metadata inconsistency (rare domains, generic authors)",
}


def run_checks(
    selected: list[str] | None,
    docs: list[Document],
    collection: str,
    report: Report,
) -> None:
    ids = selected or list(CHECKS.keys())
    for cid in ids:
        cid = cid.upper().strip()
        fn = CHECKS.get(cid)
        if fn is None:
            continue
        fn(docs, collection, report)
