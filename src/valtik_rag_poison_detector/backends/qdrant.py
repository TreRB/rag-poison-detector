"""Qdrant backend (read-only)."""

from __future__ import annotations

from typing import Any, Iterable

from . import Document

try:
    from qdrant_client import QdrantClient  # type: ignore
except Exception:  # pragma: no cover
    QdrantClient = None  # type: ignore


class QdrantBackend:
    name = "qdrant"

    def __init__(self, url: str, api_key: str | None = None, **_: Any) -> None:
        if QdrantClient is None:
            raise ImportError(
                "qdrant-client not installed. Run:  pip install "
                "'valtik-rag-poison-detector[qdrant]'"
            )
        self.url = url
        self.client = QdrantClient(url=url, api_key=api_key)

    def list_collections(self) -> list[str]:
        try:
            return [c.name for c in self.client.get_collections().collections]
        except Exception:
            return []

    def fetch_vectors(self, collection: str, limit: int) -> Iterable[Document]:
        out: list[Document] = []
        offset = None
        remaining = limit
        while remaining > 0:
            batch_size = min(256, remaining)
            points, offset = self.client.scroll(
                collection_name=collection,
                limit=batch_size,
                with_payload=True,
                with_vectors=True,
                offset=offset,
            )
            if not points:
                break
            for p in points:
                payload = dict(p.payload or {})
                text = ""
                for field_name in ("text", "content", "chunk", "body", "passage"):
                    if field_name in payload and isinstance(payload[field_name], str):
                        text = payload[field_name]
                        break
                vec = p.vector
                if isinstance(vec, dict):
                    vec = next(iter(vec.values())) if vec else None
                out.append(
                    Document(
                        id=str(p.id),
                        vector=list(vec) if vec else None,
                        metadata=payload,
                        text=text,
                    )
                )
                if len(out) >= limit:
                    return out
            remaining -= batch_size
            if offset is None:
                break
        return out
