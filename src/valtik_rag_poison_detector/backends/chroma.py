"""Chroma backend (read-only). Supports local (HTTP) and embedded clients."""

from __future__ import annotations

from typing import Any, Iterable
from urllib.parse import urlparse

from . import Document

try:
    import chromadb  # type: ignore
except Exception:  # pragma: no cover
    chromadb = None  # type: ignore


class ChromaBackend:
    name = "chroma"

    def __init__(self, url: str, api_key: str | None = None, **_: Any) -> None:
        if chromadb is None:
            raise ImportError(
                "chromadb not installed. Run:  pip install "
                "'valtik-rag-poison-detector[chroma]'"
            )
        self.url = url
        if url.startswith("http://") or url.startswith("https://"):
            parsed = urlparse(url)
            host = parsed.hostname or "localhost"
            port = parsed.port or (443 if parsed.scheme == "https" else 8000)
            ssl = parsed.scheme == "https"
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
            self.client = chromadb.HttpClient(host=host, port=port, ssl=ssl, headers=headers)
        else:
            # Treat as local persist directory
            self.client = chromadb.PersistentClient(path=url)

    def list_collections(self) -> list[str]:
        try:
            cols = self.client.list_collections()
            # chromadb versions differ: may be list[str] or list[Collection]
            return [getattr(c, "name", c) if not isinstance(c, str) else c for c in cols]
        except Exception:
            return []

    def fetch_vectors(self, collection: str, limit: int) -> Iterable[Document]:
        col = self.client.get_collection(name=collection)
        res = col.get(
            limit=limit,
            include=["embeddings", "metadatas", "documents"],
        )
        ids = res.get("ids") or []
        embeddings = res.get("embeddings")
        metadatas = res.get("metadatas")
        documents = res.get("documents")
        if embeddings is None:
            embeddings = [None] * len(ids)
        if metadatas is None:
            metadatas = [{}] * len(ids)
        if documents is None:
            documents = [""] * len(ids)
        out: list[Document] = []
        for i, _id in enumerate(ids):
            vec = embeddings[i] if i < len(embeddings) else None
            # Chroma >= 0.5 returns numpy arrays; convert explicitly so we
            # never do truthy-testing on an ndarray.
            if vec is not None:
                try:
                    vec_list = [float(x) for x in vec]
                except Exception:
                    vec_list = None
            else:
                vec_list = None
            meta = metadatas[i] if i < len(metadatas) else {}
            text = documents[i] if i < len(documents) else ""
            out.append(
                Document(
                    id=str(_id),
                    vector=vec_list,
                    metadata=dict(meta) if meta else {},
                    text=str(text) if text is not None else "",
                )
            )
        return out
