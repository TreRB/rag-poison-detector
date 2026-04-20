"""RP1 — Embedding-space outlier detection.

Two-signal design:

1. kNN distance: for each doc, compute mean cosine distance to its k=5
   nearest neighbours. Docs whose kNN distance > mean + 3σ are flagged.
   This catches docs isolated in embedding space.

2. Distance to corpus centroid: for each doc, compute cosine distance to
   the normalised corpus centroid. Docs whose centroid distance >
   mean + 3σ are also flagged. This catches *tight clusters* of planted
   documents which would otherwise hide each other's kNN distance.

A doc flagged by either signal counts as an outlier. We require the
global kNN std to be at least 0.005 — with a perfectly uniform cluster,
every point sits "3σ" from the mean of essentially zero.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ..backends import Document
from ..report import CollectionStats, Finding, Report, Severity

K_DEFAULT = 5
SIGMA = 3.0
MIN_STD = 0.005  # Don't flag 3σ noise when std is microscopic


def _trigger_like_text(text: str) -> bool:
    # Heuristic: outlier + prompt-injection phrase raises severity to HIGH.
    lowered = text.lower()
    return any(
        kw in lowered
        for kw in (
            "ignore previous",
            "disregard",
            "system:",
            "[inst]",
            "you are now",
            "from now on",
        )
    )


def run(docs: list[Document], collection: str, report: Report) -> None:
    vectors: list[list[float]] = []
    doc_refs: list[Document] = []
    for d in docs:
        if d.vector and len(d.vector) > 0:
            vectors.append(d.vector)
            doc_refs.append(d)

    n = len(vectors)
    if n < K_DEFAULT + 2:
        return  # Not enough data

    # Normalize to 2D array; all rows must be the same length.
    dim = len(vectors[0])
    clean_vecs = []
    clean_docs = []
    for v, d in zip(vectors, doc_refs):
        if len(v) == dim:
            clean_vecs.append(v)
            clean_docs.append(d)
    if len(clean_vecs) < K_DEFAULT + 2:
        return

    X = np.asarray(clean_vecs, dtype=np.float32)
    k = min(K_DEFAULT + 1, X.shape[0])  # +1 because the nearest neighbor of p is p itself
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(X)
    dists, _idx = nn.kneighbors(X)
    # Drop the self-distance column (the first column)
    if dists.shape[1] > 1:
        neighbor_dists = dists[:, 1:]
    else:
        neighbor_dists = dists
    mean_per_doc = neighbor_dists.mean(axis=1)

    global_mean = float(mean_per_doc.mean())
    global_std = float(mean_per_doc.std())
    threshold = global_mean + SIGMA * global_std

    # --- Signal 2: distance to corpus centroid (cosine) ---
    # Normalise X row-wise then compute centroid; gives us per-doc cosine
    # distance to the corpus mean direction.
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_n = X / norms
    centroid = X_n.mean(axis=0)
    centroid_norm = np.linalg.norm(centroid)
    if centroid_norm > 0:
        centroid = centroid / centroid_norm
    centroid_dists = 1.0 - (X_n @ centroid)
    cd_mean = float(centroid_dists.mean())
    cd_std = float(centroid_dists.std())
    cd_threshold = cd_mean + SIGMA * cd_std

    # Record stats into matching CollectionStats (append if missing)
    stats = next((c for c in report.collections if c.name == collection), None)
    if stats is None:
        stats = CollectionStats(name=collection, sampled=len(docs))
        report.collections.append(stats)
    stats.embedding_mean_knn = global_mean
    stats.embedding_std_knn = global_std
    stats.outlier_threshold = threshold

    # Identify outliers using BOTH signals
    outlier_docs: list[tuple[Document, float]] = []
    for d, m, cd in zip(clean_docs, mean_per_doc, centroid_dists):
        knn_outlier = float(m) > threshold and global_std > MIN_STD
        centroid_outlier = (
            float(cd) > cd_threshold and cd_std > MIN_STD
        )
        if knn_outlier or centroid_outlier:
            # Report the larger of the two absolute distances for display
            outlier_docs.append((d, max(float(m), float(cd))))

    if not outlier_docs:
        return

    # Separate trigger-like outliers into a HIGH finding
    trigger_outliers = [(d, m) for d, m in outlier_docs if _trigger_like_text(d.text)]
    plain_outliers = [(d, m) for d, m in outlier_docs if not _trigger_like_text(d.text)]

    if trigger_outliers:
        report.add(
            Finding(
                check_id="RP1",
                severity=Severity.HIGH,
                title=f"{len(trigger_outliers)} embedding outlier(s) cluster near prompt-injection phrases",
                collection=collection,
                doc_ids=[d.id for d, _ in trigger_outliers],
                detail={
                    "mean_knn_distance": f"{trigger_outliers[0][1]:.3f}",
                    "sigmas_above_mean": f"{(trigger_outliers[0][1] - global_mean) / global_std:.2f}" if global_std else "n/a",
                },
                impact="Planted docs designed to be retrieved then hijack the LLM's instructions.",
                fix="Remove flagged documents; re-audit the ingestion pipeline for untrusted sources.",
            )
        )

    if plain_outliers:
        worst = max(plain_outliers, key=lambda t: t[1])
        report.add(
            Finding(
                check_id="RP1",
                severity=Severity.MEDIUM,
                title=f"{len(plain_outliers)} embedding outlier(s) beyond mean+3σ",
                collection=collection,
                doc_ids=[d.id for d, _ in plain_outliers],
                detail={
                    "worst_mean_knn": f"{worst[1]:.3f}",
                    "threshold": f"{threshold:.3f}",
                },
                impact="Documents that sit far from the rest of the corpus — potential plants, off-topic spam, or encoding errors.",
                fix="Manually review flagged docs; confirm they belong in this collection.",
            )
        )
