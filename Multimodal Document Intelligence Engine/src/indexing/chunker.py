"""Builds unfragmented ParentBlocks and small high-precision ChildChunks."""

from __future__ import annotations

from src.models import ChildChunk, ParentBlock, ParsedElement


def _split_text(text: str, max_chars: int = 400, overlap: int = 60) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + max_chars].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def _summarize_markdown_table(md_table: str, surrounding_context: str) -> list[str]:
    """Create a table summary chunk + row-level child chunks for precise retrieval."""
    lines = [ln.strip() for ln in md_table.splitlines() if ln.strip()]
    if not lines:
        return []

    header = lines[0]
    data_rows = [ln for ln in lines[2:] if not ln.startswith("| ---")]
    ctx_hint = surrounding_context.strip()[:160]
    summary = f"Table columns: {header}. Total rows: {len(data_rows)}."
    if ctx_hint:
        summary = f"{ctx_hint} | {summary}"

    children = [summary]
    for row in data_rows:
        children.append(f"Table row ({header}): {row}")
    return children


class ParentChildBuilder:
    """Converts ParsedElements into linked ParentBlocks and ChildChunks."""

    def __init__(self, child_chunk_size: int = 400, child_overlap: int = 60) -> None:
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap

    def build(self, elements: list[ParsedElement]) -> tuple[list[ParentBlock], list[ChildChunk]]:
        parents: list[ParentBlock] = []
        children: list[ChildChunk] = []

        for elem in elements:
            parent_id = f"parent_{elem.element_id}"
            if elem.element_type == "table":
                parent_content = elem.content
                if elem.surrounding_context.strip():
                    parent_content = (
                        f"Context: {elem.surrounding_context.strip()}\n\n{elem.content}"
                    )
                child_texts = _summarize_markdown_table(elem.content, elem.surrounding_context)
            elif elem.element_type == "figure":
                parent_content = elem.content
                if elem.surrounding_context.strip():
                    parent_content = (
                        f"{elem.content}\n\nContext: {elem.surrounding_context.strip()}"
                    )
                child_texts = _split_text(elem.content, self.child_chunk_size, self.child_overlap)
            else:
                parent_content = elem.content
                child_texts = _split_text(elem.content, self.child_chunk_size, self.child_overlap)

            parents.append(
                ParentBlock(
                    parent_id=parent_id,
                    element_type=elem.element_type,
                    source_file=elem.source_file,
                    page_number=elem.page_number,
                    content=parent_content,
                    raw_image_path=elem.raw_image_path,
                )
            )

            for idx, text in enumerate(child_texts):
                children.append(
                    ChildChunk(
                        chunk_id=f"child_{elem.element_id}_{idx:03d}",
                        parent_id=parent_id,
                        element_type=elem.element_type,
                        source_file=elem.source_file,
                        page_number=elem.page_number,
                        text=text,
                    )
                )

        return parents, children
