import os
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from fpdf import FPDF
from langchain_google_genai import ChatGoogleGenerativeAI

from storage import load_all_metrics_df, load_all_red_flags_df, search_similar_chunks
from ingestion_agent import get_embedding_model

load_dotenv()

SYNTHESIS_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]


def _invoke_text_llm(prompt: str) -> str:
    """Calls Gemini with multi-model fallback and exponential backoff."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    last_error = None
    for model_name in SYNTHESIS_MODELS:
        for attempt in range(3):
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=api_key,
                    timeout=25,
                    max_retries=1,
                )
                response = llm.invoke(prompt)
                content = response.content
                if isinstance(content, list):
                    return "\n".join(
                        part.get("text", str(part)) if isinstance(part, dict) else str(part)
                        for part in content
                    ).strip()
                return str(content).strip()
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if any(code in err_str for code in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"]):
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                break

    raise RuntimeError(f"Synthesis LLM failed across all models: {last_error}")


def run_comparison_agent(selected_companies: List[str] | None = None) -> str:
    """
    Comparison Agent: Benchmarks extracted KPIs and Red Flags across companies
    and produces an institutional comparative investment & risk memo.
    """
    metrics_df = load_all_metrics_df()
    flags_df = load_all_red_flags_df()

    if metrics_df.empty:
        return "No financial metrics available yet. Please ingest at least one 10-K filing first."

    if selected_companies:
        metrics_df = metrics_df[metrics_df["company_name"].isin(selected_companies)]
        flags_df = flags_df[flags_df["company_name"].isin(selected_companies)]

    metrics_md = metrics_df[
        ["company_name", "fiscal_year", "metric_name", "value", "unit", "page_number"]
    ].to_markdown(index=False)

    flags_md = (
        flags_df[["company_name", "fiscal_year", "severity", "category", "title", "page_number"]].to_markdown(index=False)
        if not flags_df.empty
        else "No red flags logged."
    )

    prompt = f"""You are an Institutional Financial Comparison Agent.
Compare the companies below strictly using the audited KPIs and Red Flags extracted from their Form 10-K filings.

### Extracted Financial KPIs:
{metrics_md}

### Identified Red Flags:
{flags_md}

Instructions:
1. Write a crisp, executive side-by-side benchmarking analysis covering:
   - **Growth & Profitability Comparison** (Revenue, Operating Margin, EBITDA, Net Income)
   - **Liquidity & Leverage Health** (Net Debt, Free Cash Flow, solvency posture)
   - **Risk & Governance Comparison** (Contrast HIGH/MEDIUM/LOW red flags)
   - **Overall Credit & Investment Verdict**
2. Cite exact page numbers inline like `[Company Name, Page X]` for every figure or risk mentioned.
3. Never invent numbers or external facts outside the tables above.
"""
    return _invoke_text_llm(prompt)


def run_research_agent(
    question: str,
    company_filter: str = "All Companies",
    top_k: int = 5,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Research Agent (Cited RAG): Retrieves semantically relevant chunks from Qdrant
    and answers strictly from filing context with [Company, Page X] citations.
    """
    embedder = get_embedding_model()
    query_vec = embedder.embed_query(question)
    retrieved_chunks = search_similar_chunks(
        query_vector=query_vec,
        top_k=top_k,
        company_filter=company_filter,
    )

    if not retrieved_chunks:
        return (
            "No indexed filing chunks found in the vector database. Please ingest a PDF filing first.",
            [],
        )

    context_blocks = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Source {idx} | Company: {chunk['company_name']} | Year: {chunk['fiscal_year']} | Page: {chunk['page_number']}]\n"
            f"{chunk['text']}"
        )
    context_str = "\n\n".join(context_blocks)

    prompt = f"""You are a Strictly Grounded Financial Research Agent.
Answer the user's question ONLY using the retrieved Form 10-K excerpts below.

Strict Grounding & Citation Rules:
1. Every factual statement or financial number MUST include an inline citation in the exact format `[Company Name, Page X]`.
2. If the answer is NOT explicitly supported by the retrieved excerpts below, respond exactly with:
   "I cannot verify this from the indexed Form 10-K filings."
3. Do NOT use outside parametric knowledge or speculate.

Retrieved Filing Excerpts:
{context_str}

User Question: {question}
"""
    answer = _invoke_text_llm(prompt)
    return answer, retrieved_chunks


def _sanitize_pdf_text(text: str) -> str:
    """Replaces Unicode punctuation with Latin-1 safe equivalents for standard PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_audit_pdf_report(executive_summary: str) -> bytes:
    """
    Report Agent: Generates a professionally formatted downloadable PDF audit report
    combining structured KPIs, severity-sorted Red Flags, and executive synthesis.
    """
    metrics_df = load_all_metrics_df()
    flags_df = load_all_red_flags_df()

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "FinSightAI - Multi-Agent Financial Audit & Benchmark Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.cell(
        0,
        6,
        f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')} | Grounded Form 10-K Multi-Agent Pipeline",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    # Section 1: Executive Synthesis
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Executive Benchmarking & Risk Synthesis", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    clean_summary = _sanitize_pdf_text(executive_summary.replace("**", "").replace("### ", ""))
    pdf.multi_cell(0, 5.5, clean_summary)
    pdf.ln(4)

    # Section 2: Audited KPIs
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Extracted Financial KPIs (Audited & Cited)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    if metrics_df.empty:
        pdf.cell(0, 6, "No metrics extracted.", new_x="LMARGIN", new_y="NEXT")
    else:
        for _, row in metrics_df.iterrows():
            line = (
                f"* {row['company_name']} ({row['fiscal_year']}) | {row['metric_name']}: "
                f"{row['value']} {row['unit']} [Page {row['page_number']}]"
            )
            pdf.multi_cell(0, 5.2, _sanitize_pdf_text(line))
    pdf.ln(4)

    # Section 3: Forensic Red Flags
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Forensic Red Flag Risk Log", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    if flags_df.empty:
        pdf.cell(0, 6, "No red flags logged.", new_x="LMARGIN", new_y="NEXT")
    else:
        for _, row in flags_df.iterrows():
            header_line = (
                f"[{row['severity']}] {row['company_name']} ({row['fiscal_year']}) - "
                f"{row['title']} ({row['category']}, Page {row['page_number']})"
            )
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.multi_cell(0, 5.2, _sanitize_pdf_text(header_line))
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(0, 5.0, _sanitize_pdf_text(f"   Evidence: {row['evidence']}"))
            pdf.ln(1.5)

    return bytes(pdf.output())


if __name__ == "__main__":
    print("=== Testing Comparison Agent ===")
    comp = run_comparison_agent()
    print(comp[:600] + "...\n")

    print("=== Testing Research Agent (Cited RAG) ===")
    ans, chunks = run_research_agent("What debt maturity or covenant risks does NovaGrid Energy face?")
    print("Answer:", ans)
    print("Top Citation:", chunks[0]["company_name"], "Page", chunks[0]["page_number"])