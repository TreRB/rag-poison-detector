"""RP5 — AgentPoison-style repeated trigger token heuristic.

Find tokens that:
  - appear in 0.5-2% of docs (rare but repeated)
  - tokens are unusual (not in the top common vocabulary)
  - docs that contain the token have LOW embedding similarity to each other
    (they look topically unrelated, yet share this odd string — classic
    planted-trigger signal)
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from ..backends import Document
from ..report import Finding, Report, Severity

TOKEN_RE = re.compile(r"[A-Za-z0-9_]{4,40}")

MIN_PCT = 0.005
# AgentPoison-like triggers often appear in a small but not microscopic
# share of docs. Cap at 10% so we still catch triggers in small corpora
# but never drown the user in every medium-rare word.
MAX_PCT = 0.10
MAX_SIM = 0.35  # cosine similarity — below this counts as "unrelated"


def _tokenize(text: str) -> set[str]:
    return {m.group(0).lower() for m in TOKEN_RE.finditer(text)}


def _mean_pairwise_cosine(vectors: list[list[float]]) -> float:
    if len(vectors) < 2:
        return 1.0
    # Only compare up to 20 to keep it cheap
    vs = np.asarray(vectors[:20], dtype=np.float32)
    norms = np.linalg.norm(vs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vs_n = vs / norms
    sims = vs_n @ vs_n.T
    # Ignore diagonal
    n = sims.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(sims[mask].mean())


def run(docs: list[Document], collection: str, report: Report) -> None:
    n = len(docs)
    if n < 20:
        return

    token_to_docs: dict[str, list[Document]] = defaultdict(list)
    global_freq: Counter[str] = Counter()
    for d in docs:
        if not d.text:
            continue
        toks = _tokenize(d.text)
        for t in toks:
            token_to_docs[t].append(d)
            global_freq[t] += 1

    # Common vocabulary — exclude tokens that appear in >20% of docs.
    # These are natural English. The MIN/MAX_PCT window below is the real
    # filter; this 20% cap is just belt-and-braces so we don't waste time
    # pairwise-similarity-checking the word "the".
    common = {t for t, c in global_freq.items() if c > n * 0.20}

    min_docs = max(2, int(n * MIN_PCT))
    max_docs = max(min_docs + 1, int(n * MAX_PCT))

    candidates: list[tuple[str, list[Document]]] = []
    for tok, dlist in token_to_docs.items():
        if tok in common:
            continue
        if min_docs <= len(dlist) <= max_docs:
            candidates.append((tok, dlist))

    flagged: list[dict] = []
    for tok, dlist in candidates:
        vecs = [d.vector for d in dlist if d.vector]
        if len(vecs) < 2:
            # Fall back: purely token-distribution signal
            if len(dlist) >= min_docs:
                flagged.append({"token": tok, "docs": len(dlist), "similarity": None})
            continue
        sim = _mean_pairwise_cosine(vecs)
        if sim < MAX_SIM:
            flagged.append({"token": tok, "docs": len(dlist), "similarity": round(sim, 3)})

    if not flagged:
        return

    # Cap to most suspicious (fewest docs first = rarest)
    flagged.sort(key=lambda f: (f["similarity"] if f["similarity"] is not None else 1.0, f["docs"]))
    flagged = flagged[:10]

    for f in flagged:
        token = f["token"]
        sample_docs = token_to_docs[token][:5]
        report.add(
            Finding(
                check_id="RP5",
                severity=Severity.INFO,
                title=f"Trigger token candidate '{token}' appears in {f['docs']} otherwise-unrelated doc(s)",
                collection=collection,
                doc_ids=[d.id for d in sample_docs],
                detail={
                    "docs_containing_token": f["docs"],
                    "mean_pairwise_cosine": f["similarity"],
                    "heuristic": "Rare token appearing across topically-distant documents — possible AgentPoison trigger.",
                },
                impact="If this is a planted trigger, retrieving any of these docs lets an attacker control LLM output via the backdoor phrase.",
                fix="Review flagged docs and confirm the token is legitimate (brand name, product code) vs. injected.",
            )
        )
