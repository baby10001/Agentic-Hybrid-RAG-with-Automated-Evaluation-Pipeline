"""End-to-end multimodal ingestion and parent-child RAG orchestration."""

from __future__ import annotations

import time
from pathlib import Path

from src.indexing.chunker import ParentChildBuilder
from src.indexing.store import ParentChildStore
from src.models import SynthesisResult
from src.parser.pdf_parser import LayoutAwarePDFParser
from src.rag.synthesizer import MultimodalSynthesizer


class MultimodalRAGPipeline:
    """Coordinates layout-aware parsing, parent-child indexing, and multimodal synthesis."""

    def __init__(
        self,
        parser: LayoutAwarePDFParser,
        builder: ParentChildBuilder,
        store: ParentChildStore,
        synthesizer: MultimodalSynthesizer,
        child_top_k: int = 15,
        parent_top_k: int = 4,
    ) -> None:
        self.parser = parser
        self.builder = builder
        self.store = store
        self.synthesizer = synthesizer
        self.child_top_k = child_top_k
        self.parent_top_k = parent_top_k

    def ingest_pdf(self, pdf_path: Path | str) -> dict:
        """Parse a PDF, build parent-child blocks, and index into the store."""
        t0 = time.perf_counter()
        elements = self.parser.parse(pdf_path)
        parents, children = self.builder.build(elements)
        indexed_children = self.store.upsert(parents, children)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "source_file": Path(pdf_path).name,
            "elements_extracted": len(elements),
            "tables_extracted": sum(1 for e in elements if e.element_type == "table"),
            "figures_extracted": sum(1 for e in elements if e.element_type == "figure"),
            "parents_indexed": len(parents),
            "children_indexed": indexed_children,
            "latency_ms": latency_ms,
        }

    def query(self, question: str) -> SynthesisResult:
        """Run hybrid child retrieval, resolve parent blocks, and synthesize an answer."""
        t0 = time.perf_counter()
        retrieved_parents = self.store.hybrid_search(
            question,
            child_top_k=self.child_top_k,
            parent_top_k=self.parent_top_k,
        )
        answer = self.synthesizer.synthesize(question, retrieved_parents)

        tables = [rp.parent for rp in retrieved_parents if rp.parent.element_type == "table"]
        figures = [rp.parent for rp in retrieved_parents if rp.parent.element_type == "figure"]
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return SynthesisResult(
            answer=answer,
            tables=tables,
            figures=figures,
            sources=retrieved_parents,
            latency_ms=latency_ms,
        )
