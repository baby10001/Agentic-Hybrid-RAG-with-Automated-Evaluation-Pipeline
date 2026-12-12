"""Parent-child hybrid vector + lexical store (PostgreSQL/pgvector and in-memory)."""

from __future__ import annotations

import math
import re
from typing import Protocol

from src.indexing.embedder import Embedder
from src.models import ChildChunk, ParentBlock, RetrievedParent


class ParentChildStore(Protocol):
    """Protocol for storing parent blocks and hybrid-searching child chunks."""

    def upsert(self, parents: list[ParentBlock], children: list[ChildChunk]) -> int: ...

    def hybrid_search(
        self, query: str, child_top_k: int = 15, parent_top_k: int = 4
    ) -> list[RetrievedParent]: ...


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _lexical_score(query: str, text: str) -> float:
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(re.findall(r"[a-z0-9]{2,}", text.lower()))
    return len(q_tokens & t_tokens) / len(q_tokens)


def _rrf_merge(
    dense_ids: list[str],
    lexical_ids: list[str],
    k: int = 60,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    for rank, cid in enumerate(lexical_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class InMemoryParentChildStore:
    """In-memory hybrid parent-child store for fast unit tests and offline runs."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._parents: dict[str, ParentBlock] = {}
        self._children: dict[str, ChildChunk] = {}
        self._vectors: dict[str, list[float]] = {}

    def upsert(self, parents: list[ParentBlock], children: list[ChildChunk]) -> int:
        for p in parents:
            self._parents[p.parent_id] = p
        if not children:
            return 0
        vecs = self.embedder.embed_documents([c.text for c in children])
        for child, vec in zip(children, vecs, strict=True):
            self._children[child.chunk_id] = child
            self._vectors[child.chunk_id] = vec
        return len(children)

    def hybrid_search(
        self, query: str, child_top_k: int = 15, parent_top_k: int = 4
    ) -> list[RetrievedParent]:
        if not self._children:
            return []

        q_vec = self.embedder.embed_query(query)
        dense_ranked = sorted(
            self._children.keys(),
            key=lambda cid: _cosine_similarity(q_vec, self._vectors[cid]),
            reverse=True,
        )[:child_top_k]
        lexical_ranked = sorted(
            self._children.keys(),
            key=lambda cid: _lexical_score(query, self._children[cid].text),
            reverse=True,
        )[:child_top_k]

        rrf_scores = _rrf_merge(dense_ranked, lexical_ranked)
        sorted_children = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)

        parent_scores: dict[str, float] = {}
        matched_children: dict[str, list[str]] = {}
        for cid, score in sorted_children:
            child = self._children[cid]
            pid = child.parent_id
            parent_scores[pid] = max(parent_scores.get(pid, 0.0), score)
            matched_children.setdefault(pid, []).append(cid)

        ordered_parents = sorted(parent_scores.items(), key=lambda kv: kv[1], reverse=True)[
            :parent_top_k
        ]
        return [
            RetrievedParent(
                parent=self._parents[pid],
                score=round(score, 6),
                matched_children=matched_children[pid],
            )
            for pid, score in ordered_parents
            if pid in self._parents
        ]


class PgVectorParentChildStore:
    """PostgreSQL + pgvector store with hybrid dense + tsvector RRF retrieval."""

    def __init__(self, database_url: str, embedder: Embedder) -> None:
        self.database_url = database_url
        self.embedder = embedder
        self._schema_ready = False

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        dim = self.embedder.dimension
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_blocks (
                    parent_id TEXT PRIMARY KEY,
                    element_type TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    page_number INT NOT NULL,
                    content TEXT NOT NULL,
                    raw_image_path TEXT
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS child_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    parent_id TEXT NOT NULL REFERENCES parent_blocks(parent_id) ON DELETE CASCADE,
                    element_type TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    page_number INT NOT NULL,
                    text TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_child_tsv ON child_chunks USING GIN (tsv);"
            )
            conn.commit()
        self._schema_ready = True

    def upsert(self, parents: list[ParentBlock], children: list[ChildChunk]) -> int:
        self.ensure_schema()
        vecs = self.embedder.embed_documents([c.text for c in children]) if children else []

        with self._connect() as conn, conn.cursor() as cur:
            for p in parents:
                cur.execute(
                    """
                    INSERT INTO parent_blocks (parent_id, element_type, source_file, page_number, content, raw_image_path)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (parent_id) DO UPDATE SET
                        element_type = EXCLUDED.element_type,
                        source_file = EXCLUDED.source_file,
                        page_number = EXCLUDED.page_number,
                        content = EXCLUDED.content,
                        raw_image_path = EXCLUDED.raw_image_path;
                    """,
                    (p.parent_id, p.element_type, p.source_file, p.page_number, p.content, p.raw_image_path),
                )

            for child, vec in zip(children, vecs, strict=True):
                cur.execute(
                    """
                    INSERT INTO child_chunks (chunk_id, parent_id, element_type, source_file, page_number, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        parent_id = EXCLUDED.parent_id,
                        element_type = EXCLUDED.element_type,
                        source_file = EXCLUDED.source_file,
                        page_number = EXCLUDED.page_number,
                        text = EXCLUDED.text,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        child.chunk_id,
                        child.parent_id,
                        child.element_type,
                        child.source_file,
                        child.page_number,
                        child.text,
                        vec,
                    ),
                )
            conn.commit()
        return len(children)

    def hybrid_search(
        self, query: str, child_top_k: int = 15, parent_top_k: int = 4
    ) -> list[RetrievedParent]:
        self.ensure_schema()
        q_vec = self.embedder.embed_query(query)

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, parent_id
                FROM child_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (q_vec, child_top_k),
            )
            dense_rows = cur.fetchall()

            cur.execute(
                """
                SELECT chunk_id, parent_id
                FROM child_chunks, plainto_tsquery('english', %s) q
                WHERE tsv @@ q
                ORDER BY ts_rank_cd(tsv, q) DESC
                LIMIT %s;
                """,
                (query, child_top_k),
            )
            lexical_rows = cur.fetchall()

            dense_ids = [r[0] for r in dense_rows]
            lexical_ids = [r[0] for r in lexical_rows]
            child_to_parent = {r[0]: r[1] for r in [*dense_rows, *lexical_rows]}

            rrf_scores = _rrf_merge(dense_ids, lexical_ids)
            parent_scores: dict[str, float] = {}
            matched_children: dict[str, list[str]] = {}
            for cid, score in rrf_scores.items():
                pid = child_to_parent[cid]
                parent_scores[pid] = max(parent_scores.get(pid, 0.0), score)
                matched_children.setdefault(pid, []).append(cid)

            top_pids = [
                pid
                for pid, _ in sorted(parent_scores.items(), key=lambda kv: kv[1], reverse=True)[
                    :parent_top_k
                ]
            ]
            if not top_pids:
                return []

            cur.execute(
                """
                SELECT parent_id, element_type, source_file, page_number, content, raw_image_path
                FROM parent_blocks
                WHERE parent_id = ANY(%s);
                """,
                (top_pids,),
            )
            parent_map = {
                row[0]: ParentBlock(
                    parent_id=row[0],
                    element_type=row[1],
                    source_file=row[2],
                    page_number=row[3],
                    content=row[4],
                    raw_image_path=row[5],
                )
                for row in cur.fetchall()
            }

        return [
            RetrievedParent(
                parent=parent_map[pid],
                score=round(parent_scores[pid], 6),
                matched_children=matched_children[pid],
            )
            for pid in top_pids
            if pid in parent_map
        ]
