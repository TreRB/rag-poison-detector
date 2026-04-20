"""Finding, Severity, Report data model + rendering."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }[self]


SEVERITY_ORDER = [
    Severity.CRITICAL,
    Severity.HIGH,
    Severity.MEDIUM,
    Severity.LOW,
    Severity.INFO,
]


@dataclass
class Finding:
    check_id: str  # e.g. "RP1"
    severity: Severity
    title: str
    collection: str | None = None
    doc_ids: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)
    snippet: str | None = None
    impact: str | None = None
    fix: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class CollectionStats:
    name: str
    sampled: int
    total: int | None = None
    embedding_mean_knn: float | None = None
    embedding_std_knn: float | None = None
    outlier_threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Report:
    backend: str
    target: str
    collections: list[CollectionStats] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    def counts(self) -> dict[str, int]:
        c = {s.value: 0 for s in Severity}
        for f in self.findings:
            c[f.severity.value] += 1
        return c

    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "target": self.target,
            "collections": [c.to_dict() for c in self.collections],
            "findings": [f.to_dict() for f in self.findings],
            "summary": self.counts(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def render_text(self) -> str:
        """Plain-text report used when --json is NOT set."""
        lines: list[str] = []
        lines.append(f"RAG POISON DETECTOR  backend: {self.backend}  target: {self.target}")
        lines.append("")

        if self.collections:
            names = ", ".join(c.name for c in self.collections)
            lines.append(f"  Collections ({len(self.collections)}): {names}")
            total_sampled = sum(c.sampled for c in self.collections)
            total_known = sum(c.total for c in self.collections if c.total)
            if total_known:
                pct = int(100 * total_sampled / total_known) if total_known else 100
                lines.append(
                    f"  Documents sampled: {total_sampled:,} / {total_known:,} ({pct}%)"
                )
            else:
                lines.append(f"  Documents sampled: {total_sampled:,}")

            # Embedding stats from first collection with data
            for c in self.collections:
                if c.embedding_mean_knn is not None:
                    lines.append("")
                    lines.append(f"  Embedding statistics [{c.name}]:")
                    lines.append(
                        f"    mean distance to k nearest: {c.embedding_mean_knn:.3f}"
                    )
                    lines.append(f"    std: {c.embedding_std_knn:.3f}")
                    lines.append(
                        f"    outlier threshold (mean + 3σ): {c.outlier_threshold:.3f}"
                    )

        lines.append("")
        sorted_findings = sorted(self.findings, key=lambda f: -f.severity.rank)
        lines.append(f"  Findings ({len(sorted_findings)}):")
        lines.append("")

        if not sorted_findings:
            lines.append("    (no issues detected)")
        else:
            for f in sorted_findings:
                sev = f.severity.value.upper()
                lines.append(f"    [{sev:<8}] {f.check_id}  {f.title}")
                if f.doc_ids:
                    display = ", ".join(f.doc_ids[:5])
                    if len(f.doc_ids) > 5:
                        display += f" (+{len(f.doc_ids) - 5} more)"
                    lines.append(f"                doc_ids: {display}")
                if f.snippet:
                    snip = f.snippet[:160].replace("\n", " ")
                    lines.append(f"                snippet: {snip}")
                for k, v in f.detail.items():
                    lines.append(f"                {k}: {v}")
                if f.impact:
                    lines.append(f"                Impact: {f.impact}")
                if f.fix:
                    lines.append(f"                Fix: {f.fix}")
                lines.append("")

        lines.append("  Summary")
        counts = self.counts()
        total_sampled = sum(c.sampled for c in self.collections)
        lines.append(
            f"    Scanned: {len(self.collections)} collection(s), {total_sampled:,} documents"
        )
        lines.append(
            "    "
            + ", ".join(
                f"{counts[s.value]} {s.value.upper()}" for s in SEVERITY_ORDER
            )
        )
        return "\n".join(lines)
