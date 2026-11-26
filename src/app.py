import os
import tempfile
import streamlit as st
import pandas as pd

from storage import load_all_metrics_df, load_all_red_flags_df
from ingestion_agent import generate_sample_filings
from analysis_agents import run_filing_pipeline
from synthesis_agents import (
    run_comparison_agent,
    run_research_agent,
    generate_audit_pdf_report,
)

st.set_page_config(
    page_title="FinSightAI | Multi-Agent Financial Analyst",
    page_icon="📈",
    layout="wide",
)

st.title("📈 FinSightAI: Multi-Agent Financial Intelligence & Risk Auditor")
st.caption(
    "LangGraph Multi-Agent Pipeline (Document Agent → KPI Extraction Agent → Forensic Red Flag Auditor → Cited RAG & Report Synthesis)"
)

# --- SIDEBAR: INGESTION & REPORT EXPORT ---
with st.sidebar:
    st.header("1. Ingest Form 10-K Filings")

    if st.button("⚡ Load & Audit Sample 10-Ks", use_container_width=True):
        with st.spinner("Running 3-Agent LangGraph Pipeline on Apex Cloud & NovaGrid Energy..."):
            samples = generate_sample_filings()
            for sample in samples:
                state = run_filing_pipeline(
                    file_path=sample["file_path"],
                    company_name=sample["company_name"],
                    fiscal_year=sample["fiscal_year"],
                )
                with st.expander(f"✅ {sample['company_name']} ({sample['fiscal_year']})", expanded=False):
                    for log in state["status_log"]:
                        st.write(f"• {log}")
        st.success("Sample filings ingested & audited!")
        st.rerun()

    st.divider()
    st.subheader("Upload Custom Financial PDF")
    uploaded_pdf = st.file_uploader("Upload 10-K / Annual Report (PDF)", type=["pdf"])
    custom_company = st.text_input("Company Name", placeholder="e.g., Infosys Ltd")
    custom_fy = st.text_input("Fiscal Year", value="FY2026")

    if st.button("🚀 Run LangGraph Audit", type="primary", use_container_width=True):
        if not uploaded_pdf or not custom_company.strip():
            st.error("Please upload a PDF and enter the Company Name.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_pdf.read())
                tmp_path = tmp_file.name

            try:
                with st.spinner(f"Running LangGraph Agents on {custom_company}..."):
                    state = run_filing_pipeline(
                        file_path=tmp_path,
                        company_name=custom_company.strip(),
                        fiscal_year=custom_fy.strip() or "FY2026",
                    )
                if state.get("error"):
                    st.error(state["error"])
                else:
                    st.success(f"Completed audit for {custom_company}!")
                    for log in state["status_log"]:
                        st.caption(f"✓ {log}")
                    st.rerun()
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    st.divider()
    st.header("2. Executive PDF Export")
    if st.button("📄 Generate Audit PDF Report", use_container_width=True):
        with st.spinner("Synthesizing executive memo & compiling PDF..."):
            summary_text = run_comparison_agent()
            pdf_bytes = generate_audit_pdf_report(summary_text)
            st.session_state["audit_pdf_bytes"] = pdf_bytes

    if "audit_pdf_bytes" in st.session_state:
        st.download_button(
            label="⬇️ Download FinSightAI_Audit_Report.pdf",
            data=st.session_state["audit_pdf_bytes"],
            file_name="FinSightAI_Audit_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

# --- LOAD CURRENT WAREHOUSE STATE ---
metrics_df = load_all_metrics_df()
flags_df = load_all_red_flags_df()
companies = sorted(metrics_df["company_name"].unique().tolist()) if not metrics_df.empty else []

# --- MAIN WORKSPACE TABS ---
tab_dashboard, tab_benchmark, tab_research = st.tabs(
    [
        "📊 Audited KPIs & Red Flags",
        "⚖️ Multi-Company Benchmarking",
        "🔍 Cited Financial Research (RAG)",
    ]
)

with tab_dashboard:
    if metrics_df.empty:
        st.info(
            "👈 Click **Load & Audit Sample 10-Ks** in the sidebar (or upload your own Form 10-K PDF) to populate the warehouse."
        )
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Companies Audited", len(companies))
        col2.metric("Verified KPIs Extracted", len(metrics_df))
        col3.metric("Total Red Flags", len(flags_df))
        high_risk_count = len(flags_df[flags_df["severity"] == "HIGH"]) if not flags_df.empty else 0
        col4.metric("HIGH Severity Alerts", high_risk_count)

        st.subheader("Audited Financial KPIs (USD Millions / Percent)")
        usd_df = metrics_df[metrics_df["unit"] == "USD Millions"]
        if not usd_df.empty:
            pivot_chart = usd_df.pivot_table(
                index="metric_name", columns="company_name", values="value", aggfunc="first"
            )
            st.bar_chart(pivot_chart)

        st.dataframe(
            metrics_df[
                ["company_name", "fiscal_year", "metric_name", "value", "unit", "page_number", "source_quote"]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("🚨 Forensic Red Flag Risk Log")
        if flags_df.empty:
            st.success("No material red flags logged.")
        else:
            for _, row in flags_df.iterrows():
                sev = row["severity"]
                badge = "🔴 HIGH" if sev == "HIGH" else ("🟠 MEDIUM" if sev == "MEDIUM" else "🟡 LOW")
                with st.container(border=True):
                    st.markdown(
                        f"**{badge} | {row['company_name']} ({row['fiscal_year']}) — {row['title']}** "
                        f"*(Category: {row['category']} | Page {row['page_number']})*"
                    )
                    st.write(row["evidence"])

with tab_benchmark:
    st.subheader("Institutional Multi-Company Benchmarking")
    if len(companies) < 1:
        st.info("Ingest at least one company filing to run comparative analysis.")
    else:
        selected = st.multiselect(
            "Select companies to benchmark:",
            options=companies,
            default=companies,
        )
        if st.button("🧠 Generate Comparative Memo", type="primary"):
            if not selected:
                st.warning("Select at least one company.")
            else:
                with st.spinner("Comparison Agent aligning fiscal metrics & auditing risk differentials..."):
                    memo = run_comparison_agent(selected_companies=selected)
                    st.session_state["comparison_memo"] = memo

        if "comparison_memo" in st.session_state:
            st.markdown(st.session_state["comparison_memo"])

with tab_research:
    st.subheader("Strictly Grounded Financial Q&A (Page-Cited RAG)")
    company_scope = st.selectbox(
        "Filter filing scope:",
        options=["All Companies"] + companies,
    )

    sample_q = st.radio(
        "Quick audit prompts:",
        options=[
            "Custom question...",
            "What debt maturity or covenant risks does NovaGrid Energy face?",
            "Compare the auditor opinions and internal control weaknesses across both companies.",
            "What is the capital structure of Apex Cloud Corp in FY2028?",
        ],
        horizontal=False,
    )

    user_q = st.text_input(
        "Ask a question grounded in the indexed 10-K filings:",
        value="" if sample_q == "Custom question..." else sample_q,
        placeholder="e.g., What environmental lawsuits or regulatory risks are disclosed?",
    )

    if st.button("🔎 Run Cited Research Agent", type="primary"):
        if not user_q.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Retrieving Qdrant chunks & verifying page citations..."):
                answer, chunks = run_research_agent(
                    question=user_q.strip(),
                    company_filter=company_scope,
                )
            st.markdown("### Answer")
            st.markdown(answer)

            if chunks:
                with st.expander(f"📚 Retrieved Filing Citations ({len(chunks)} chunks)", expanded=True):
                    for idx, ch in enumerate(chunks, start=1):
                        st.markdown(
                            f"**[{idx}] {ch['company_name']} ({ch['fiscal_year']}) — Page {ch['page_number']}** "
                            f"*(Cosine Similarity: {ch['score']})*"
                        )
                        st.caption(ch["text"])