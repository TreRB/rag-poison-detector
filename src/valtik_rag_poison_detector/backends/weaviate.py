"""Weaviate backend (read-only). Uses weaviate-client v4."""

from __future__ import annotations

from typing import Any, Iterable

from . import Document

try:
    import weaviate  # type: ignore
    from weaviate.classes.init import Auth  # type: ignore
except Exception:  # pragma: no cover
    weaviate = None  # type: ignore
    Auth = None  # type: ignore


class WeaviateBackend:
    name = "weaviate"

    def __init__(self, url: str, api_key: str | None = None, **_: Any) -> None:
        if weaviate is None:
            raise ImportError(
                "weaviate-client not installed. Run:  pip install "
                "'valtik-rag-poison-detector[weaviate]'"
            )
        self.url = url
        auth = Auth.api_key(api_key) if api_key else None
        # Prefer REST URL; if user passes a full cluster URL, connect_to_custom.
        if url.startswith("http"):
            self.client = weaviate.connect_to_custom(
                http_host=url.split("://", 1)[1].split(":")[0],
                http_port=int(url.rsplit(":", 1)[-1].rstrip("/")) if ":" in url.split("://", 1)[1] else 80,
                http_secure=url.startswith("https"),
                grpc_host=url.split("://", 1)[1].split(":")[0],
                grpc_port=50051,
                grpc_secure=url.startswith("https"),
                auth_credentials=auth,
            )
        else:
            self.client = weaviate.connect_to_wcs(cluster_url=url, auth_credentials=auth)

    def list_collections(self) -> list[str]:
        try:
            return list(self.client.collections.list_all().keys())
        except Exception:
            return []

    def fetch_vectors(self, collection: str, limit: int) -> Iterable[Document]:
        col = self.client.collections.get(collection)
        out: list[Document] = []
        # iterator() yields objects with include_vector=True
        for obj in col.iterator(include_vector=True):
            props = dict(obj.properties or {})
            # Look for any common text field
            text = ""
            for field_name in ("text", "content", "chunk", "body", "passage"):
                if field_name in props and isinstance(props[field_name], str):
                    text = props[field_name]
                    break
            vec = obj.vector
            if isinstance(vec, dict):
                # Named vectors: take the first one
                vec = next(iter(vec.values())) if vec else None
            out.append(
                Document(
                    id=str(obj.uuid),
                    vector=list(vec) if vec else None,
                    metadata=props,
                    text=text,
                )
            )
            if len(out) >= limit:
                break
        return out

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.client.close()
        except Exception:
            pass
