"""Streamlit frontend displaying multimodal answers, Markdown tables, and cropped PDF figures."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Multimodal Document Intelligence Engine",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Multimodal Document Intelligence Engine")
st.caption("Ask questions across multi-column narrative text, financial tables, and charts.")

with st.sidebar:
    st.header("1. Ingest Complex PDF")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded is not None and st.button("Ingest Uploaded PDF", type="primary"):
        with st.spinner("Parsing layout, tables, and charts..."):
            resp = httpx.post(
                f"{API_BASE_URL}/ingest",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                timeout=120.0,
            )
        if resp.status_code == 200:
            data = resp.json()
            st.success(
                f"Indexed {data['children_indexed']} child chunks across "
                f"{data['parents_indexed']} parent blocks "
                f"({data['tables_extracted']} tables, {data['figures_extracted']} figures)."
            )
        else:
            st.error(f"Ingestion failed: {resp.text}")

    if st.button("Ingest Sample Financial Report"):
        with st.spinner("Parsing sample PDF..."):
            resp = httpx.post(
                f"{API_BASE_URL}/ingest",
                data={"file_path": "data/samples/quarterly_financial_report.pdf"},
                timeout=120.0,
            )
        if resp.status_code == 200:
            st.success("Sample financial report indexed.")
        else:
            st.error(f"Sample ingestion failed: {resp.text}")

st.header("2. Query Document Intelligence")
question = st.text_input(
    "Enter your question:",
    placeholder="e.g., What was Q3 Cloud Revenue and how did operating margin trend?",
)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving parent blocks and synthesizing..."):
        resp = httpx.post(
            f"{API_BASE_URL}/query",
            json={"question": question.strip()},
            timeout=120.0,
        )

    if resp.status_code != 200:
        st.error(f"Query failed: {resp.text}")
    else:
        payload = resp.json()
        st.subheader("Synthesized Answer")
        st.write(payload["answer"])
        st.caption(f"Latency: {payload['latency_ms']:.1f} ms")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Extracted Markdown Tables")
            tables = payload.get("tables", [])
            if not tables:
                st.info("No tables were retrieved for this query.")
            for tbl in tables:
                st.markdown(f"**{tbl['source_file']} — Page {tbl['page_number']}**")
                st.markdown(tbl["content"])

        with col2:
            st.subheader("Cropped Source Figures")
            figures = payload.get("figures", [])
            if not figures:
                st.info("No figures were retrieved for this query.")
            for fig in figures:
                st.markdown(f"**{fig['source_file']} — Page {fig['page_number']}**")
                if fig.get("image_url"):
                    st.image(f"{API_BASE_URL}{fig['image_url']}", use_container_width=True)
                st.caption(fig["description"])
