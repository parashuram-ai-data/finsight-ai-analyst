import os
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

from schemas import FinSightGraphState, ExtractionOutput, RedFlagOutput
from storage import clear_company_records, save_metrics, save_red_flags
from ingestion_agent import parse_pdf_pages, index_pages_to_qdrant, generate_sample_filings

load_dotenv()

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]


def _invoke_structured_llm(schema_cls, prompt: str):
    """Calls Gemini Flash with strict Pydantic structured output and exponential backoff."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    last_error = None
    for model_name in GEMINI_MODELS:
        for attempt in range(3):
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=api_key,
                    timeout=30,
                    max_retries=1,
                )
                structured_llm = llm.with_structured_output(schema_cls)
                return structured_llm.invoke(prompt)
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if any(code in err_str for code in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"]):
                    wait_sec = 2 * (2 ** attempt)
                    print(f"    [Retry] {model_name} busy ({err_str[:45]}...). Waiting {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                break

    raise RuntimeError(f"Structured LLM call failed across all fallback models: {last_error}")


def _format_pages_for_prompt(pages: List[Dict[str, Any]], max_pages: int = 15) -> str:
    """Formats extracted PDF pages while staying within free-tier token limits for large PDFs."""
    blocks = []
    for p in pages[:max_pages]:
        blocks.append(f"--- [PAGE {p['page_number']}] ---\n{p['text'][:3500]}")
    return "\n\n".join(blocks)


def ingest_document_node(state: FinSightGraphState) -> Dict[str, Any]:
    """LangGraph Node 1: Parses PDF pages and indexes page-cited embeddings into Qdrant."""
    pages = parse_pdf_pages(state["file_path"])
    if not pages:
        return {
            "raw_pages": [],
            "chunks_indexed": 0,
            "error": "No readable text could be extracted from the uploaded PDF.",
            "status_log": state.get("status_log", []) + ["Ingestion failed: empty PDF text."],
        }

    chunks_count = index_pages_to_qdrant(
        pages=pages,
        company_name=state["company_name"],
        fiscal_year=state["fiscal_year"],
    )
    return {
        "raw_pages": pages,
        "chunks_indexed": chunks_count,
        "error": None,
        "status_log": state.get("status_log", [])
        + [f"Document Agent: Parsed {len(pages)} pages and indexed {chunks_count} vector chunks into Qdrant."],
    }


def kpi_extraction_node(state: FinSightGraphState) -> Dict[str, Any]:
    """LangGraph Node 2: Extracts normalized financial KPIs with exact page citations."""
    if state.get("error"):
        return {}

    formatted_doc = _format_pages_for_prompt(state["raw_pages"])
    prompt = f"""You are an Institutional Financial Extraction Agent.
Analyze the following Form 10-K / financial filing for {state['company_name']} ({state['fiscal_year']}).

Extract all explicitly stated financial KPIs (specifically looking for: Revenue, EBITDA, Net Income, Net Debt, Operating Margin, Free Cash Flow).
Strict Rules:
1. Never guess or calculate numbers not explicitly stated in the text.
2. Normalize monetary values to USD Millions (e.g., $1,420.0 million -> 1420.0). For percentages like Operating Margin (e.g., 24.5%), store 24.5 and set unit="Percent".
3. Record the exact 1-indexed [PAGE X] number and a short verbatim source_quote proving the figure.
4. Set company_name="{state['company_name']}" and fiscal_year="{state['fiscal_year']}".

Filing Content:
{formatted_doc}
"""
    result: ExtractionOutput = _invoke_structured_llm(ExtractionOutput, prompt)
    metrics_dicts = [m.model_dump() for m in result.metrics]

    clear_company_records(state["company_name"], state["fiscal_year"])
    save_metrics(metrics_dicts)

    return {
        "extracted_metrics": metrics_dicts,
        "status_log": state.get("status_log", [])
        + [f"Extraction Agent: Extracted and persisted {len(metrics_dicts)} verified KPIs to SQLite."],
    }


def red_flag_auditor_node(state: FinSightGraphState) -> Dict[str, Any]:
    """LangGraph Node 3: Audits quantitative & qualitative financial risks with severity ratings."""
    if state.get("error"):
        return {}

    formatted_doc = _format_pages_for_prompt(state["raw_pages"])
    prompt = f"""You are a Senior Forensic Financial Risk Auditor (Red Flag Agent).
Review the filing for {state['company_name']} ({state['fiscal_year']}) alongside its extracted metrics:
{state.get('extracted_metrics', [])}

Identify material financial, liquidity, margin, legal, or audit red flags.
Strict Rules:
1. Ground every red flag strictly in the provided filing text or extracted metrics—never invent external facts.
2. Classify severity accurately:
   - HIGH: Going concern warnings, imminent debt maturity / covenant breach risk, negative free cash flow with high leverage, material audit weaknesses, or major regulatory lawsuits.
   - MEDIUM: Notable customer/cloud concentration or moderate margin pressure.
   - LOW: Minor immaterial disputes with negligible financial exposure.
3. Cite the exact 1-indexed [PAGE X] where the risk appears.
4. Set company_name="{state['company_name']}" and fiscal_year="{state['fiscal_year']}".

Filing Content:
{formatted_doc}
"""
    result: RedFlagOutput = _invoke_structured_llm(RedFlagOutput, prompt)
    flags_dicts = [f.model_dump() for f in result.red_flags]
    save_red_flags(flags_dicts)

    return {
        "red_flags": flags_dicts,
        "status_log": state.get("status_log", [])
        + [f"Red Flag Auditor: Logged {len(flags_dicts)} risk findings to SQLite."],
    }


def build_finsight_workflow():
    """Compiles the stateful LangGraph multi-agent pipeline."""
    graph = StateGraph(FinSightGraphState)

    graph.add_node("ingest_document", ingest_document_node)
    graph.add_node("extract_kpis", kpi_extraction_node)
    graph.add_node("audit_red_flags", red_flag_auditor_node)

    graph.add_edge(START, "ingest_document")
    graph.add_edge("ingest_document", "extract_kpis")
    graph.add_edge("extract_kpis", "audit_red_flags")
    graph.add_edge("audit_red_flags", END)

    return graph.compile()


def run_filing_pipeline(file_path: str, company_name: str, fiscal_year: str) -> FinSightGraphState:
    """Executes the full LangGraph ingestion -> extraction -> red-flag pipeline for one PDF."""
    workflow = build_finsight_workflow()
    initial_state: FinSightGraphState = {
        "file_path": file_path,
        "company_name": company_name,
        "fiscal_year": fiscal_year,
        "raw_pages": [],
        "chunks_indexed": 0,
        "extracted_metrics": [],
        "red_flags": [],
        "status_log": [],
        "error": None,
    }
    return workflow.invoke(initial_state)


if __name__ == "__main__":
    samples = generate_sample_filings()
    for sample in samples:
        print(f"\n=== Running LangGraph Pipeline: {sample['company_name']} ({sample['fiscal_year']}) ===")
        final_state = run_filing_pipeline(
            file_path=sample["file_path"],
            company_name=sample["company_name"],
            fiscal_year=sample["fiscal_year"],
        )
        for step in final_state["status_log"]:
            print("  ->", step)
        print(f"  KPIs extracted: {len(final_state['extracted_metrics'])} | Red Flags: {len(final_state['red_flags'])}")
        for rf in final_state["red_flags"]:
            print(f"     [{rf['severity']}] {rf['title']} (Page {rf['page_number']})")