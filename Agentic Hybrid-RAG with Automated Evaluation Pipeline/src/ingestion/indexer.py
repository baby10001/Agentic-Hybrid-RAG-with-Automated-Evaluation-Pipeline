"""Qdrant hybrid collection management and batch document indexing."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from src.ingestion.chunker import SemanticRecursiveChunker
from src.ingestion.embedder import DenseEmbedder, SparseEmbedder
from src.models import DocumentChunk

_SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown"}


@dataclass
class IngestResult:
    """Summary of an ingestion run."""

    files_processed: list[str]
    chunks_indexed: int
    collection_name: str


def _point_uuid(chunk_id: str) -> str:
    """Convert a string chunk_id into a deterministic UUIDv5 for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hybrid-rag:{chunk_id}"))


class QdrantHybridIndexer:
    """Indexes DocumentChunks into Qdrant with dense + sparse named vectors."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        chunker: SemanticRecursiveChunker | None = None,
        batch_size: int = 32,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.chunker = chunker or SemanticRecursiveChunker()
        self.batch_size = batch_size

    def ensure_collection(self) -> None:
        """Create the Qdrant hybrid collection if it does not already exist."""
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.dense_embedder.dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed and upsert chunks into Qdrant in batches."""
        if not chunks:
            return 0
        self.ensure_collection()

        total = 0
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            texts = [c.text for c in batch]
            dense_vecs = self.dense_embedder.embed_documents(texts)
            sparse_vecs = self.sparse_embedder.embed_documents(texts)

            points = [
                models.PointStruct(
                    id=_point_uuid(chunk.chunk_id),
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(
                            indices=sparse_vec.indices,
                            values=sparse_vec.values,
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "source_file": chunk.source_file,
                        "page_number": chunk.page_number,
                        "section_header": chunk.section_header,
                    },
                )
                for chunk, dense_vec, sparse_vec in zip(batch, dense_vecs, sparse_vecs, strict=True)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
            total += len(points)
        return total

    def ingest_paths(self, paths: list[Path | str]) -> IngestResult:
        """Discover, chunk, and index all PDF/Markdown files from the given paths."""
        discovered: list[Path] = []
        for raw_path in paths:
            p = Path(raw_path)
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in _SUPPORTED_EXTENSIONS:
                        discovered.append(child)
            elif p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS:
                discovered.append(p)

        all_chunks: list[DocumentChunk] = []
        files_processed: list[str] = []
        for file_path in discovered:
            file_chunks = self.chunker.chunk_file(file_path)
            all_chunks.extend(file_chunks)
            files_processed.append(file_path.name)

        indexed = self.index_chunks(all_chunks)
        return IngestResult(
            files_processed=files_processed,
            chunks_indexed=indexed,
            collection_name=self.collection_name,
        )
