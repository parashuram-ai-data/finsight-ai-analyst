import atexit
import os
import uuid
from typing import List, Dict, Any
from pypdf import PdfReader
from fpdf import FPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client.models import PointStruct

from storage import upsert_document_chunks, get_qdrant_client, DATA_DIR

_embeddings_model: HuggingFaceEmbeddings | None = None


def _clean_shutdown() -> None:
    try:
        get_qdrant_client().close()
    except Exception:
        pass


atexit.register(_clean_shutdown)


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embeddings_model
    if _embeddings_model is None:
        _embeddings_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings_model


def parse_pdf_pages(file_path: str) -> List[Dict[str, Any]]:
    """Extracts text page-by-page while preserving exact 1-indexed page numbers."""
    reader = PdfReader(file_path)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page_number": idx, "text": text})
    return pages


def index_pages_to_qdrant(
    pages: List[Dict[str, Any]],
    company_name: str,
    fiscal_year: str,
) -> int:
    """Chunks page text with overlap and upserts page-cited vectors into Qdrant."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " "],
    )
    embedder = get_embedding_model()

    chunk_texts: List[str] = []
    chunk_metadatas: List[Dict[str, Any]] = []

    for page in pages:
        p_num = page["page_number"]
        sub_chunks = splitter.split_text(page["text"])
        for c_idx, chunk in enumerate(sub_chunks):
            chunk_texts.append(chunk)
            chunk_metadatas.append(
                {
                    "company_name": company_name,
                    "fiscal_year": fiscal_year,
                    "page_number": p_num,
                    "chunk_index": c_idx,
                    "text": chunk,
                }
            )

    if not chunk_texts:
        return 0

    vectors = embedder.embed_documents(chunk_texts)
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload=meta,
        )
        for vec, meta in zip(vectors, chunk_metadatas)
    ]

    upsert_document_chunks(points)
    return len(points)


def _write_multi_page_pdf(output_path: str, title: str, page_sections: List[str]) -> None:
    """Helper to generate clean multi-page financial filing PDFs for benchmarking."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for idx, section_text in enumerate(page_sections, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, f"{title}  |  Page {idx}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        pdf.set_font("Helvetica", "", 10.5)
        pdf.multi_cell(0, 6, section_text)

    pdf.output(output_path)


def generate_sample_filings() -> List[Dict[str, str]]:
    """
    Generates two realistic 3-page Form 10-K financial filings in data/samples/
    so users can benchmark strong vs. distressed companies immediately.
    """
    sample_dir = os.path.join(DATA_DIR, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    apex_path = os.path.join(sample_dir, "Apex_Cloud_Corp_FY2026_10K.pdf")
    novagrid_path = os.path.join(sample_dir, "NovaGrid_Energy_FY2026_10K.pdf")

    apex_pages = [
        (
            "ITEM 1. BUSINESS OVERVIEW - APEX CLOUD CORP (FY2026)\n"
            "Apex Cloud Corp provides enterprise data lakehouse and AI observability software across North America and EMEA.\n"
            "During Fiscal Year 2026, enterprise net retention reached 124%, driven by multi-year AI infrastructure contracts.\n"
            "Management maintained disciplined operating expenses while expanding R&D investments in automated governance."
        ),
        (
            "ITEM 7. CONSOLIDATED FINANCIAL HIGHLIGHTS (IN USD MILLIONS)\n"
            "For the fiscal year ended December 31, 2026, Apex Cloud Corp reported the following audited results:\n"
            "- Revenue: $1,420.0 million (up 22.4% YoY from $1,160.0 million in FY2025)\n"
            "- EBITDA: $385.0 million\n"
            "- Net Income: $248.0 million\n"
            "- Operating Margin: 24.5%\n"
            "- Free Cash Flow: $310.0 million\n"
            "- Net Debt: $120.0 million (supported by $680.0 million in unrestricted cash and equivalents)."
        ),
        (
            "ITEM 1A. RISK FACTORS & LEGAL PROCEEDINGS\n"
            "1. Cloud Hyperscaler Concentration: Approximately 38% of customer workloads run on a single cloud infrastructure provider.\n"
            "2. Intellectual Property Notice: A minor patent licensing dispute filed in Q3 FY2026 is currently in early mediation; "
            "legal counsel estimates maximum exposure under $8.0 million with no material impact on liquidity or ongoing operations.\n"
            "Auditor Opinion: Unqualified clean audit opinion issued with zero material weaknesses in internal controls."
        ),
    ]

    novagrid_pages = [
        (
            "ITEM 1. BUSINESS OVERVIEW - NOVAGRID ENERGY LTD (FY2026)\n"
            "NovaGrid Energy Ltd operates regional grid storage installations and industrial turbine servicing facilities.\n"
            "Supply chain delays in battery cell procurement and aggressive price discounting pressured commercial deliveries throughout FY2026."
        ),
        (
            "ITEM 7. CONSOLIDATED FINANCIAL HIGHLIGHTS (IN USD MILLIONS)\n"
            "For the fiscal year ended December 31, 2026, NovaGrid Energy Ltd reported the following results:\n"
            "- Revenue: $980.0 million (down 6.2% YoY from $1,045.0 million in FY2025)\n"
            "- EBITDA: $94.0 million\n"
            "- Net Income: -$42.0 million (net loss driven by restructuring and interest charges)\n"
            "- Operating Margin: 5.8% (compressed sharply from 14.1% in FY2025)\n"
            "- Free Cash Flow: -$65.0 million\n"
            "- Net Debt: $1,150.0 million (Net Debt-to-EBITDA ratio of 12.2x)."
        ),
        (
            "ITEM 1A. CRITICAL RISK FACTORS, COVENANTS & LITIGATION\n"
            "1. Debt Covenant & Liquidity Warning (Going Concern Risk): NovaGrid has $410.0 million in senior secured notes maturing "
            "within 9 months. Management disclosed substantial doubt regarding compliance with its Q2 FY2027 interest coverage covenant "
            "unless emergency refinancing is secured.\n"
            "2. Regulatory Environmental Class Action: The company faces a $190.0 million federal environmental remediation lawsuit "
            "following coolant leaks at two industrial sites, alongside an auditor material weakness finding in revenue recognition."
        ),
    ]

    _write_multi_page_pdf(apex_path, "Apex Cloud Corp - Form 10-K (FY2026)", apex_pages)
    _write_multi_page_pdf(novagrid_path, "NovaGrid Energy Ltd - Form 10-K (FY2026)", novagrid_pages)

    return [
        {"file_path": apex_path, "company_name": "Apex Cloud Corp", "fiscal_year": "FY2026"},
        {"file_path": novagrid_path, "company_name": "NovaGrid Energy Ltd", "fiscal_year": "FY2026"},
    ]


if __name__ == "__main__":
    samples = generate_sample_filings()
    for s in samples:
        pages = parse_pdf_pages(s["file_path"])
        count = index_pages_to_qdrant(pages, s["company_name"], s["fiscal_year"])
        print(f"Indexed {s['company_name']} ({s['fiscal_year']}): {len(pages)} pages -> {count} vector chunks.")