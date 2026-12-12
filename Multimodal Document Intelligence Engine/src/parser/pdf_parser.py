"""Layout-aware PDF parser extracting multi-column text, Markdown tables, and cropped figures."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf as fitz

from src.models import ParsedElement
from src.parser.vision import FallbackVisionDescriber, VisionDescriber


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted table rows into a GitHub-flavored Markdown table."""
    cleaned_rows = [
        [str(cell or "").replace("\n", " ").strip() for cell in row]
        for row in rows
        if any(cell is not None and str(cell).strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body])


def _rects_overlap(a: fitz.Rect, b: fitz.Rect, margin: float = 2.0) -> bool:
    expanded = fitz.Rect(b.x0 - margin, b.y0 - margin, b.x1 + margin, b.y1 + margin)
    return a.intersects(expanded)


def _sort_multicolumn_blocks(blocks: list[tuple[fitz.Rect, str]], page_width: float) -> list[str]:
    """Order text blocks respecting two-column layouts when detected."""
    if not blocks:
        return []
    mid = page_width * 0.48
    narrow_blocks = [b for b in blocks if (b[0].x1 - b[0].x0) < page_width * 0.55]
    left_col = [b for b in narrow_blocks if b[0].x1 <= mid + 20]
    right_col = [b for b in narrow_blocks if b[0].x0 >= mid - 20]

    # If both columns are meaningfully populated, read full-width headers first, then left, then right
    if len(left_col) >= 2 and len(right_col) >= 2:
        full_width = [b for b in blocks if b not in left_col and b not in right_col]
        full_width.sort(key=lambda b: (round(b[0].y0, 1), b[0].x0))
        left_col.sort(key=lambda b: (round(b[0].y0, 1), b[0].x0))
        right_col.sort(key=lambda b: (round(b[0].y0, 1), b[0].x0))
        ordered = full_width + left_col + right_col
    else:
        ordered = sorted(blocks, key=lambda b: (round(b[0].y0, 1), b[0].x0))

    return [text for _, text in ordered if text.strip()]


class LayoutAwarePDFParser:
    """Parses complex PDFs into narrative text, Markdown tables, and Vision-described figures."""

    def __init__(
        self,
        figures_dir: Path | str = "data/extracted_figures",
        vision_describer: VisionDescriber | None = None,
    ) -> None:
        self.figures_dir = Path(figures_dir)
        self.vision_describer = vision_describer or FallbackVisionDescriber()

    def parse(self, pdf_path: Path | str) -> list[ParsedElement]:
        """Parse a PDF file into structured text, table, and figure elements."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        self.figures_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(path))
        elements: list[ParsedElement] = []
        stem = path.stem.replace(" ", "_").lower()[:24]

        try:
            for page_idx, page in enumerate(doc, start=1):
                table_rects: list[fitz.Rect] = []
                table_elements: list[ParsedElement] = []

                # 1. Extract tables via PyMuPDF find_tables()
                tables = page.find_tables()
                for t_idx, table in enumerate(tables.tables):
                    rect = fitz.Rect(table.bbox)
                    md_table = _table_to_markdown(table.extract())
                    if not md_table:
                        continue
                    table_rects.append(rect)
                    eid = self._make_id(path.name, page_idx, "table", t_idx, md_table)
                    table_elements.append(
                        ParsedElement(
                            element_id=eid,
                            element_type="table",
                            source_file=path.name,
                            page_number=page_idx,
                            content=md_table,
                            bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                        )
                    )

                # 2. Extract multi-column narrative text outside table boxes
                raw_blocks = page.get_text("blocks")
                text_blocks: list[tuple[fitz.Rect, str]] = []
                for blk in raw_blocks:
                    # blk: (x0, y0, x1, y1, text, block_no, block_type)
                    if blk[6] != 0:  # skip image blocks
                        continue
                    rect = fitz.Rect(blk[:4])
                    text = str(blk[4]).strip()
                    if not text:
                        continue
                    if any(_rects_overlap(rect, tr) for tr in table_rects):
                        continue
                    text_blocks.append((rect, text))

                ordered_texts = _sort_multicolumn_blocks(text_blocks, page.rect.width)
                page_narrative = "\n\n".join(ordered_texts).strip()

                if page_narrative:
                    eid = self._make_id(path.name, page_idx, "text", 0, page_narrative)
                    elements.append(
                        ParsedElement(
                            element_id=eid,
                            element_type="text",
                            source_file=path.name,
                            page_number=page_idx,
                            content=page_narrative,
                        )
                    )

                for te in table_elements:
                    te.surrounding_context = page_narrative[:500]
                    elements.append(te)

                # 3. Extract embedded raster images and vector chart clusters
                figure_rects = self._collect_figure_rects(page, table_rects)
                for f_idx, f_rect in enumerate(figure_rects):
                    pix = page.get_pixmap(clip=f_rect, matrix=fitz.Matrix(2, 2))
                    fig_name = f"{stem}_p{page_idx}_fig{f_idx}.png"
                    fig_path = self.figures_dir / fig_name
                    pix.save(str(fig_path))

                    description = self.vision_describer.describe_figure(
                        fig_path, surrounding_context=page_narrative[:500]
                    )
                    eid = self._make_id(path.name, page_idx, "figure", f_idx, description)
                    elements.append(
                        ParsedElement(
                            element_id=eid,
                            element_type="figure",
                            source_file=path.name,
                            page_number=page_idx,
                            content=description,
                            raw_image_path=str(fig_path),
                            surrounding_context=page_narrative[:500],
                            bbox=(f_rect.x0, f_rect.y0, f_rect.x1, f_rect.y1),
                        )
                    )
        finally:
            doc.close()

        return elements

    def _collect_figure_rects(
        self, page: fitz.Page, table_rects: list[fitz.Rect]
    ) -> list[fitz.Rect]:
        """Collect bounding boxes for raster images and vector-drawn charts (excluding tables)."""
        candidates: list[fitz.Rect] = []

        for img in page.get_images(full=True):
            xref = img[0]
            for rect in page.get_image_rects(xref):
                if rect.width >= 40 and rect.height >= 40:
                    candidates.append(rect)

        # Cluster vector drawings (bar/line charts) that don't overlap tables
        for rect in page.cluster_drawings():
            if (
                rect.width >= 80
                and rect.height >= 60
                and not any(_rects_overlap(rect, tr, margin=5.0) for tr in table_rects)
            ):
                candidates.append(rect)

        # Deduplicate overlapping figure boxes
        merged: list[fitz.Rect] = []
        for rect in candidates:
            if not any(_rects_overlap(rect, existing, margin=6.0) for existing in merged):
                merged.append(rect)
        return merged

    @staticmethod
    def _make_id(source: str, page: int, kind: str, idx: int, content: str) -> str:
        digest = hashlib.sha256(f"{source}:{page}:{kind}:{idx}:{content}".encode()).hexdigest()[:8]
        return f"{kind}_p{page}_{idx}_{digest}"
