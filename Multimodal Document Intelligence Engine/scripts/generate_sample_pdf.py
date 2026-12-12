"""Generate a realistic complex multi-column PDF with a financial table and vector bar chart."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz


def build_sample_pdf(output_path: Path | str = "data/samples/quarterly_financial_report.pdf") -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()

    # --- Page 1: Two-column layout + Financial Table ---
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((45, 50), "FY2026 Quarterly Financial & Cloud Operations Report", fontsize=16, fontname="helv")

    left_col = fitz.Rect(45, 75, 285, 310)
    right_col = fitz.Rect(310, 75, 550, 310)
    p1.insert_textbox(
        left_col,
        "Executive Summary\n\n"
        "Enterprise cloud adoption accelerated in FY2026, driving 28% year-over-year "
        "recurring revenue growth. Multi-region AI inference workloads accounted for "
        "42% of new enterprise bookings across North America and EMEA.",
        fontsize=10,
    )
    p1.insert_textbox(
        right_col,
        "Margin & Cost Discipline\n\n"
        "Operating margin expanded from 18.5% in Q1 to 24.0% in Q4 through GPU "
        "autoscaling, spot capacity reservation, and quantized model serving across "
        "primary production clusters.",
        fontsize=10,
    )

    p1.insert_text((45, 340), "Table 1: Quarterly Revenue & Margin Breakdown ($M)", fontsize=11)

    headers = ["Quarter", "Cloud Revenue ($M)", "AI Platform ($M)", "Operating Margin"]
    rows = [
        ["Q1 2026", "120.4", "34.2", "18.5%"],
        ["Q2 2026", "132.8", "41.0", "20.1%"],
        ["Q3 2026", "148.5", "52.6", "22.4%"],
        ["Q4 2026", "165.0", "64.8", "24.0%"],
    ]
    all_rows = [headers, *rows]
    x0, y0 = 45, 355
    col_widths = [100, 140, 130, 135]
    row_h = 28

    for r_idx, row in enumerate(all_rows):
        y = y0 + r_idx * row_h
        x = x0
        for c_idx, cell in enumerate(row):
            w = col_widths[c_idx]
            rect = fitz.Rect(x, y, x + w, y + row_h)
            fill = (0.90, 0.93, 0.98) if r_idx == 0 else None
            p1.draw_rect(rect, color=(0.2, 0.2, 0.2), fill=fill, width=0.8)
            p1.insert_text((x + 8, y + 18), cell, fontsize=10)
            x += w

    # --- Page 2: Vector Bar Chart + Commentary ---
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((45, 50), "Figure 1: Quarterly Cloud Revenue Growth Trajectory ($M)", fontsize=13)

    chart_box = fitz.Rect(60, 80, 520, 320)
    p2.draw_rect(chart_box, color=(0.3, 0.3, 0.3), width=1.0)
    # Axes
    p2.draw_line((100, 100), (100, 285), color=(0.1, 0.1, 0.1), width=1.2)
    p2.draw_line((100, 285), (490, 285), color=(0.1, 0.1, 0.1), width=1.2)

    bars = [("Q1", 120.4), ("Q2", 132.8), ("Q3", 148.5), ("Q4", 165.0)]
    for idx, (label, val) in enumerate(bars):
        bx = 135 + idx * 85
        bar_h = (val / 180.0) * 160.0
        bar_rect = fitz.Rect(bx, 285 - bar_h, bx + 45, 285)
        p2.draw_rect(bar_rect, color=(0.1, 0.3, 0.7), fill=(0.25, 0.50, 0.85), width=0.8)
        p2.insert_text((bx + 12, 302), label, fontsize=10)
        p2.insert_text((bx + 6, 280 - bar_h), f"${val}", fontsize=9)

    p2.insert_textbox(
        fitz.Rect(60, 350, 520, 460),
        "Chart Analysis: Cloud revenue climbed steadily every quarter from $120.4M in Q1 "
        "to $165.0M in Q4 (+37.0% Q4 vs Q1), driven by AI Platform expansion.",
        fontsize=10,
    )

    doc.save(str(path))
    doc.close()
    return path


if __name__ == "__main__":
    out = build_sample_pdf()
    print(f"Generated sample PDF at {out}")
