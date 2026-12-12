"""Unit tests for parent-child chunking and hybrid RRF resolution."""

import hashlib
import re

from src.indexing.chunker import ParentChildBuilder
from src.indexing.store import InMemoryParentChildStore
from src.models import ParsedElement


class _DeterministicEmbedder:
    dimension = 32

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dimension
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dimension
            v[idx] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


def test_parent_child_resolves_full_unfragmented_table() -> None:
    md_table = (
        "| Quarter | Cloud Revenue ($M) | Operating Margin |\n"
        "| --- | --- | --- |\n"
        "| Q1 2026 | 120.4 | 18.5% |\n"
        "| Q3 2026 | 148.5 | 22.4% |"
    )
    elements = [
        ParsedElement(
            element_id="tbl_01",
            element_type="table",
            source_file="report.pdf",
            page_number=1,
            content=md_table,
            surrounding_context="Quarterly revenue performance summary.",
        ),
        ParsedElement(
            element_id="txt_01",
            element_type="text",
            source_file="report.pdf",
            page_number=2,
            content="Unrelated appendix about office lease agreements.",
        ),
    ]

    builder = ParentChildBuilder()
    parents, children = builder.build(elements)

    assert len(parents) == 2
    # Table produces summary + 2 row children = 3 children
    table_children = [c for c in children if c.parent_id == "parent_tbl_01"]
    assert len(table_children) == 3

    store = InMemoryParentChildStore(embedder=_DeterministicEmbedder())
    count = store.upsert(parents, children)
    assert count == len(children)

    results = store.hybrid_search("What was Q3 2026 Cloud Revenue and Operating Margin?", parent_top_k=2)
    assert len(results) >= 1
    top_parent = results[0].parent
    assert top_parent.parent_id == "parent_tbl_01"
    # Generator receives the full unfragmented Markdown table + context
    assert "| Q1 2026 | 120.4 | 18.5% |" in top_parent.content
    assert "| Q3 2026 | 148.5 | 22.4% |" in top_parent.content
    assert len(results[0].matched_children) >= 1
