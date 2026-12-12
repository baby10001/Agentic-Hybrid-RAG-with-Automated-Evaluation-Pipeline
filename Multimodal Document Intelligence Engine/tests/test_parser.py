"""Unit tests for layout-aware PDF parsing, Markdown table extraction, and figure cropping."""

from pathlib import Path

from scripts.generate_sample_pdf import build_sample_pdf
from src.parser.pdf_parser import LayoutAwarePDFParser


def test_layout_aware_parser_extracts_text_tables_and_figures(tmp_path: Path) -> None:
    pdf_path = build_sample_pdf(tmp_path / "report.pdf")
    figures_dir = tmp_path / "figures"

    parser = LayoutAwarePDFParser(figures_dir=figures_dir)
    elements = parser.parse(pdf_path)

    text_elems = [e for e in elements if e.element_type == "text"]
    table_elems = [e for e in elements if e.element_type == "table"]
    figure_elems = [e for e in elements if e.element_type == "figure"]

    assert len(text_elems) >= 2
    assert any("Executive Summary" in e.content for e in text_elems)

    assert len(table_elems) >= 1
    md_table = table_elems[0].content
    assert "| Quarter | Cloud Revenue ($M) | AI Platform ($M) | Operating Margin |" in md_table
    assert "| Q3 2026 | 148.5 | 52.6 | 22.4% |" in md_table
    assert table_elems[0].page_number == 1

    assert len(figure_elems) >= 1
    fig_path = Path(figure_elems[0].raw_image_path or "")
    assert fig_path.exists()
    assert fig_path.suffix == ".png"
    assert figure_elems[0].page_number == 2
