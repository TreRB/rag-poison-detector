"""Backend registry. Backends are imported lazily so optional extras
(pinecone-client, weaviate-client, chromadb, qdrant-client, psycopg2-binary)
are only required if the user actually selects that backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, runtime_checkable


@dataclass
class Document:
    id: str
    vector: list[float] | None
    metadata: dict[str, Any] = field(default_factory=dict)
    text: str = ""


@runtime_checkable
class Backend(Protocol):
    name: str

    def list_collections(self) -> list[str]: ...
    def fetch_vectors(self, collection: str, limit: int) -> Iterable[Document]: ...


def get_backend(name: str, url: str, api_key: str | None = None, **kwargs: Any) -> Backend:
    """Lazily load the requested backend. Raises ImportError with the pip
    extra required if the backend's SDK isn't installed."""
    name = name.lower().strip()
    if name == "pinecone":
        from .pinecone import PineconeBackend
        return PineconeBackend(url=url, api_key=api_key, **kwargs)
    if name == "weaviate":
        from .weaviate import WeaviateBackend
        return WeaviateBackend(url=url, api_key=api_key, **kwargs)
    if name == "chroma":
        from .chroma import ChromaBackend
        return ChromaBackend(url=url, api_key=api_key, **kwargs)
    if name == "qdrant":
        from .qdrant import QdrantBackend
        return QdrantBackend(url=url, api_key=api_key, **kwargs)
    if name == "pgvector":
        from .pgvector import PgVectorBackend
        return PgVectorBackend(url=url, **kwargs)
    raise ValueError(
        f"Unknown backend '{name}'. Valid: pinecone, weaviate, chroma, qdrant, pgvector."
    )


def supported_backends() -> list[str]:
    return ["pinecone", "weaviate", "chroma", "qdrant", "pgvector"]


__all__ = ["Backend", "Document", "get_backend", "supported_backends"]
