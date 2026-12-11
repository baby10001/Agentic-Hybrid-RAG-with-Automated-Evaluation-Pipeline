"""Semantic and recursive chunking for PDF and Markdown documents."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from src.models import DocumentChunk

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PDF_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*)\s+[A-Z][^\n]{2,70}|[A-Z][A-Z0-9\s\-:]{3,60})$"
)
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _make_chunk_id(source_file: str, page_number: int | None, index: int, text: str) -> str:
    """Create a deterministic, citation-friendly chunk identifier."""
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(source_file).stem).strip("_").lower()[:24] or "doc"
    page_part = f"p{page_number}" if page_number is not None else "p0"
    digest = hashlib.sha256(f"{source_file}:{page_part}:{index}:{text}".encode()).hexdigest()[:6]
    return f"{stem}_{page_part}_{index:03d}_{digest}"


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int, separators: list[str] | None = None) -> list[str]:
    """Recursively split text into chunks bounded by chunk_size with overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    seps = _SEPARATORS if separators is None else separators
    if not seps:
        # Hard character-level fallback
        step = max(1, chunk_size - chunk_overlap)
        return [cleaned[i : i + chunk_size].strip() for i in range(0, len(cleaned), step) if cleaned[i : i + chunk_size].strip()]

    sep = seps[0]
    remaining_seps = seps[1:]

    if sep == "":
        return _recursive_split(cleaned, chunk_size, chunk_overlap, [])

    parts = cleaned.split(sep)
    if len(parts) == 1:
        return _recursive_split(cleaned, chunk_size, chunk_overlap, remaining_seps)

    chunks: list[str] = []
    current = ""
    joiner = sep if sep != ". " else ". "

    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        candidate = f"{current}{joiner}{piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                overlap_text = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                current = f"{overlap_text}{joiner}{piece}".strip() if overlap_text else piece
            else:
                current = piece

            if len(current) > chunk_size:
                sub_chunks = _recursive_split(current, chunk_size, chunk_overlap, remaining_seps)
                chunks.extend(sub_chunks[:-1])
                current = sub_chunks[-1] if sub_chunks else ""

    if current:
        chunks.append(current)

    return chunks


class SemanticRecursiveChunker:
    """Chunks PDF and Markdown files while preserving structural metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_file(self, file_path: Path | str) -> list[DocumentChunk]:
        """Chunk a PDF or Markdown file based on its extension."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix in {".md", ".markdown"}:
            return self.chunk_markdown(path.read_text(encoding="utf-8"), source_file=path.name)
        if suffix == ".pdf":
            return self.chunk_pdf(path)
        raise ValueError(f"Unsupported file type '{suffix}' for {path.name}. Supported: .pdf, .md")

    def chunk_markdown(self, content: str, source_file: str) -> list[DocumentChunk]:
        """Split Markdown by heading sections first, then recursively within each section."""
        sections: list[tuple[str | None, str]] = []
        current_header: str | None = None
        buffer: list[str] = []

        for line in content.splitlines():
            match = _MD_HEADING_RE.match(line)
            if match:
                if buffer:
                    text = "\n".join(buffer).strip()
                    if text:
                        sections.append((current_header, text))
                    buffer.clear()
                current_header = match.group(2).strip()
            else:
                buffer.append(line)

        if buffer:
            text = "\n".join(buffer).strip()
            if text:
                sections.append((current_header, text))

        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        for header, section_text in sections:
            for piece in _recursive_split(section_text, self.chunk_size, self.chunk_overlap):
                chunks.append(
                    DocumentChunk(
                        chunk_id=_make_chunk_id(source_file, None, chunk_idx, piece),
                        text=piece,
                        source_file=source_file,
                        page_number=None,
                        section_header=header,
                    )
                )
                chunk_idx += 1
        return chunks

    def chunk_pdf(self, file_path: Path | str) -> list[DocumentChunk]:
        """Extract text page-by-page from a PDF and chunk with page and heading metadata."""
        path = Path(file_path)
        reader = PdfReader(str(path))
        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        current_header: str | None = None

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue

            # Detect leading or standalone section headers on the page
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            page_sections: list[tuple[str | None, str]] = []
            buf: list[str] = []

            for ln in lines:
                if _PDF_HEADING_RE.match(ln) and len(ln) <= 75:
                    if buf:
                        page_sections.append((current_header, "\n".join(buf)))
                        buf.clear()
                    current_header = ln
                else:
                    buf.append(ln)
            if buf:
                page_sections.append((current_header, "\n".join(buf)))

            for header, section_text in page_sections:
                for piece in _recursive_split(section_text, self.chunk_size, self.chunk_overlap):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=_make_chunk_id(path.name, page_num, chunk_idx, piece),
                            text=piece,
                            source_file=path.name,
                            page_number=page_num,
                            section_header=header,
                        )
                    )
                    chunk_idx += 1

        return chunks
