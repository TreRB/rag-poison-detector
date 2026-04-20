"""pgvector backend (read-only) using psycopg2.

Convention: a "collection" is a table with at least an id column, a
`vector` or `embedding` column of type pgvector, and optionally a `text`
or `content` column plus a `metadata` jsonb column.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

from . import Document

try:
    import psycopg2  # type: ignore
    import psycopg2.extras  # type: ignore
except Exception:  # pragma: no cover
    psycopg2 = None  # type: ignore


TEXT_COLUMN_CANDIDATES = ("text", "content", "chunk", "body", "passage", "document")
VECTOR_COLUMN_CANDIDATES = ("embedding", "vector", "embeddings")
METADATA_COLUMN_CANDIDATES = ("metadata", "meta", "properties")


class PgVectorBackend:
    name = "pgvector"

    def __init__(self, url: str, **_: Any) -> None:
        if psycopg2 is None:
            raise ImportError(
                "psycopg2-binary not installed. Run:  pip install "
                "'valtik-rag-poison-detector[pgvector]'"
            )
        self.url = url
        self.conn = psycopg2.connect(url)
        # Explicitly set session to read-only so we cannot accidentally write.
        self.conn.set_session(readonly=True, autocommit=True)

    def list_collections(self) -> list[str]:
        """Return tables that look like vector stores (have a pgvector column)."""
        q = """
            SELECT DISTINCT table_schema || '.' || table_name AS fq
            FROM information_schema.columns
            WHERE udt_name = 'vector'
               OR data_type = 'USER-DEFINED' AND udt_name IN ('vector', 'halfvec')
            ORDER BY fq
        """
        try:
            with self.conn.cursor() as cur:
                cur.execute(q)
                rows = cur.fetchall()
            return [r[0] for r in rows]
        except Exception:
            return []

    def _columns(self, schema: str, table: str) -> list[tuple[str, str]]:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name, udt_name
                FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s
                """,
                (schema, table),
            )
            return list(cur.fetchall())

    def fetch_vectors(self, collection: str, limit: int) -> Iterable[Document]:
        # Parse schema.table
        if "." in collection:
            schema, table = collection.split(".", 1)
        else:
            schema, table = "public", collection
        cols = self._columns(schema, table)
        col_names = {name.lower() for name, _ in cols}

        id_col = "id" if "id" in col_names else next((n for n, _ in cols), None)
        vector_col = next(
            (n for n in VECTOR_COLUMN_CANDIDATES if n in col_names), None
        )
        if vector_col is None:
            # Find first vector-typed column
            for name, udt in cols:
                if udt == "vector":
                    vector_col = name
                    break
        text_col = next((n for n in TEXT_COLUMN_CANDIDATES if n in col_names), None)
        meta_col = next((n for n in METADATA_COLUMN_CANDIDATES if n in col_names), None)

        select_parts = [f'"{id_col}" AS id']
        if vector_col:
            select_parts.append(f'"{vector_col}"::text AS vector_text')
        else:
            select_parts.append("NULL AS vector_text")
        if text_col:
            select_parts.append(f'"{text_col}" AS text')
        else:
            select_parts.append("NULL AS text")
        if meta_col:
            select_parts.append(f'"{meta_col}" AS metadata')
        else:
            select_parts.append("NULL AS metadata")

        query = (
            f'SELECT {", ".join(select_parts)} '
            f'FROM "{schema}"."{table}" LIMIT %s'
        )
        out: list[Document] = []
        with self.conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(query, (limit,))
            for row in cur:
                vec: list[float] | None = None
                vt = row.get("vector_text")
                if vt:
                    s = vt.strip().strip("[]")
                    try:
                        vec = [float(x) for x in s.split(",") if x.strip()]
                    except ValueError:
                        vec = None
                meta_raw = row.get("metadata")
                if isinstance(meta_raw, str):
                    try:
                        meta = json.loads(meta_raw)
                    except Exception:
                        meta = {"_raw": meta_raw}
                elif isinstance(meta_raw, dict):
                    meta = meta_raw
                else:
                    meta = {}
                out.append(
                    Document(
                        id=str(row["id"]),
                        vector=vec,
                        metadata=meta or {},
                        text=str(row.get("text") or ""),
                    )
                )
        return out

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.conn.close()
        except Exception:
            pass
