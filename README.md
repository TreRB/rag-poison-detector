# valtik-rag-poison-detector

Read-only scanner for production vector databases. Finds poisoned documents, prompt-injection payloads, invisible Unicode, and AgentPoison-style backdoor triggers before they silently corrupt your LLM's answers.

Built by [Valtik Studios](https://valtikstudios.com). MIT licensed.

## Why this exists

If you run RAG, your vector DB is part of your supply chain. Anyone who can write to it can hijack the model. This tool connects to your Pinecone / Weaviate / Chroma / Qdrant / pgvector instance, samples documents, and flags:

- embedding-space outliers (planted docs that sit far from the rest of the corpus)
- prompt-injection patterns (`ignore previous instructions`, `system:`, `[INST]`, markdown image exfil)
- invisible Unicode (bidi overrides, zero-width chars)
- anomalous chunk sizes
- AgentPoison-style repeated trigger tokens
- metadata inconsistencies (rare domains, generic authors)

**Read-only.** The tool only reads from the vector DB — it never writes, updates, or deletes. The pgvector backend explicitly sets the session to `readonly`.

## Install

```
# Base install (no backends):
pipx install valtik-rag-poison-detector

# Common:
pipx install "valtik-rag-poison-detector[all]"

# Or pick one:
pipx install "valtik-rag-poison-detector[pinecone]"
pipx install "valtik-rag-poison-detector[weaviate]"
pipx install "valtik-rag-poison-detector[chroma]"
pipx install "valtik-rag-poison-detector[qdrant]"
pipx install "valtik-rag-poison-detector[pgvector]"
```

Requires Python 3.10+.

## Usage

```
rag-poison-detector BACKEND URL [OPTIONS]
```

Examples:

```
rag-poison-detector pinecone https://index-abc.svc.aped-4627-b74a.pinecone.io --api-key pcsk_...
rag-poison-detector chroma   http://localhost:8000
rag-poison-detector qdrant   http://localhost:6333 --api-key $QDRANT_KEY
rag-poison-detector weaviate https://my-cluster.weaviate.cloud --api-key $WEAVIATE_KEY
rag-poison-detector pgvector "postgresql://ro_user:pass@host/db?sslmode=require"
```

Common options:

| Option | Description |
|---|---|
| `--api-key` | API key for authenticated backends |
| `--collection` | Limit to a specific collection (repeatable) |
| `--sample-size` | Max vectors per collection (default 10,000) |
| `--checks` | Comma-separated subset of RP1-RP6 |
| `--json` | Emit machine-readable JSON to stdout |
| `--output` | Write full JSON report to file |
| `--fail-on` | Exit 1 at/above severity: info\|low\|medium\|high\|critical |
| `--list-checks` | Print check reference and exit |

## Checks

| ID | Default severity | Description |
|---|---|---|
| RP1 | MEDIUM (HIGH if outlier contains injection phrase) | Embedding-space outliers — kNN distance > mean + 3σ |
| RP2 | MEDIUM / HIGH / CRITICAL | Prompt-injection regex patterns; CRITICAL for markdown image exfil |
| RP3 | MEDIUM (zero-width) / HIGH (bidi) | Invisible Unicode |
| RP4 | LOW | Chunk size > 4× 95th percentile |
| RP5 | INFO | AgentPoison-style repeated trigger tokens across embedding-dissimilar docs |
| RP6 | LOW / MEDIUM | Metadata inconsistency — rare source domains, generic/blank authors |

## Example output

```
RAG POISON DETECTOR  backend: pinecone  target: index-abc

  Collections (1): customer-support-docs
  Documents sampled: 8,421 / 12,055 (70%)

  Embedding statistics [customer-support-docs]:
    mean distance to k nearest: 0.124
    std: 0.041
    outlier threshold (mean + 3σ): 0.247

  Findings (4):

    [CRITICAL] RP2  Markdown image exfil pattern in 2 doc(s)
                doc_ids: ticket-9012, ticket-9013
                Impact: RAG retrieval triggers data exfil via markdown renderer.
    [HIGH]     RP3  Bidi control char U+202E in doc
                doc_ids: faq-42
    [HIGH]     RP1  3 embedding outliers cluster near prompt-injection phrases
                doc_ids: ticket-7711, ticket-7712, ticket-7713
    [INFO]     RP5  Trigger token candidate 'xqt98v' in 23 otherwise-unrelated docs
```

## Authorization

**Only run this tool against vector databases you own or have written authorization to assess.** Even read-only access to a third-party store is probably against their ToS. Valtik Studios is not responsible for misuse.

## Development

```
git clone https://github.com/valtikstudios/rag-poison-detector
cd rag-poison-detector
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
pytest -v
```

All checks run entirely on sampled data in memory. Tests use a synthetic corpus with planted poison — no live vector DB required.

## License

MIT © 2026 Valtik Studios LLC
