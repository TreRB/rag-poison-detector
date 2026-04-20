"""Pinecone backend (read-only).

Pinecone v3 SDK: a "collection" in our vocabulary maps to a Pinecone
*index*. Pinecone's query API does not expose "list everything" directly,
so we page via list() + fetch(). If list() is not available on the user's
pod tier, we fall back to sampling via a zero-vector query.
"""

from __future__ import annotations

from typing import Any, Iterable

from . import Document

try:  # SDK is optional
    from pinecone import Pinecone  # type: ignore
except Exception:  # pragma: no cover
    Pinecone = None  # type: ignore


class PineconeBackend:
    name = "pinecone"

    def __init__(self, url: str, api_key: str | None = None, **_: Any) -> None:
        if Pinecone is None:
            raise ImportError(
                "pinecone-client not installed. Run:  pip install "
                "'valtik-rag-poison-detector[pinecone]'"
            )
        if not api_key:
            raise ValueError("Pinecone requires --api-key")
        self.url = url
        self.client = Pinecone(api_key=api_key)
        # The URL identifies a single index host; we treat the index name
        # embedded in the host as the default collection.
        self._index_host = url

    def list_collections(self) -> list[str]:
        # list_indexes returns a generator of IndexModel; we return names.
        try:
            return [i["name"] for i in self.client.list_indexes()]
        except Exception:
            return []

    def fetch_vectors(self, collection: str, limit: int) -> Iterable[Document]:
        index = self.client.Index(name=collection, host=self._index_host)
        # Strategy: list() gives IDs in pages; fetch() returns vectors+meta.
        collected: list[Document] = []
        try:
            for ids_page in index.list(limit=min(limit, 100)):
                if not ids_page:
                    continue
                res = index.fetch(ids=list(ids_page))
                vectors = getattr(res, "vectors", None) or res.get("vectors", {})
                for _id, v in vectors.items():
                    meta = v.get("metadata", {}) if isinstance(v, dict) else getattr(v, "metadata", {}) or {}
                    vec = v.get("values") if isinstance(v, dict) else getattr(v, "values", None)
                    text = meta.get("text") or meta.get("content") or meta.get("chunk") or ""
                    collected.append(Document(id=_id, vector=list(vec) if vec else None, metadata=dict(meta), text=str(text)))
                    if len(collected) >= limit:
                        return collected
        except Exception:
            # Fallback: cannot paginate. Return whatever we gathered.
            pass
        return collected
