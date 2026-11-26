# FinSightAI: Multi-Agent Financial Intelligence & Forensic Risk Auditor

A production-grade, 100% pure-Python **LangGraph Multi-Agent System** for automated Form 10-K financial analysis, structured KPI extraction, forensic red-flag risk auditing, cross-company benchmarking, and page-cited RAG research.

Built for institutional-grade source grounding: every extracted financial metric, risk finding, and conversational answer is backed by strict **Pydantic schemas** and exact `[Company Name, Page X]` citations.

---

## Architecture & Multi-Agent Workflow

FinSightAI orchestrates specialized AI agents across three distinct phases using a stateful **LangGraph (`StateGraph`)** pipeline backed by a hybrid **Qdrant + SQLite** storage layer:

1. **Phase 1 — Ingestion (`src/ingestion_agent.py`):**
   - Parses raw Form 10-K / annual report PDFs page-by-page (`pypdf`) while preserving exact 1-indexed `page_number` metadata.
   - Splits text into overlapping semantic chunks (`RecursiveCharacterTextSplitter`) and generates local 384-d embeddings (`sentence-transformers/all-MiniLM-L6-v2`) persisted in **Qdrant**.
2. **Phase 2 — Extraction & Forensic Audit (`src/analysis_agents.py`):**
   - **KPI Extraction Agent:** Uses Gemini Flash with strict Pydantic structured outputs (`with_structured_output`) to extract normalized financial metrics (`Revenue`, `EBITDA`, `Net Income`, `Net Debt`, `Operating Margin`, `Free Cash Flow`) with verbatim source quotes and page numbers into **SQLite**.
   - **Red Flag Auditor Agent:** Evaluates both quantitative financial health (leverage ratios, negative free cash flow, margin compression) and qualitative risk disclosures (going concern warnings, debt covenants, litigation, auditor material weaknesses), assigning `HIGH` / `MEDIUM` / `LOW` severity scores with exact page citations.
   - **Resilience Layer:** Multi-model fallback chain (`gemini-3.5-flash-lite` -> `gemini-3.8-flash` -> `gemini-3.6-flash`) with exponential backoff against transient rate limits.
3. **Phase 3 — Synthesis & Grounded Research (`src/synthesis_agents.py`):**
   - **Comparison Agent:** Aligns fiscal periods across audited companies in SQLite to generate a side-by-side institutional benchmarking memo.
   - **Research Agent (Cited RAG):** Performs cosine similarity retrieval in Qdrant with metadata filtering and enforces strict zero-hallucination refusal guardrails (`"I cannot verify this from the indexed Form 10-K filings."`).
   - **Report Agent:** Compiles audited KPIs, severity-ranked Red Flags, and executive synthesis into a downloadable **PDF Audit Report** (`fpdf2`).

---

## Project Structure

```text
finsight-ai-analyst/
├── data/                   # Local Qdrant vector storage, SQLite warehouse & sample 10-Ks (gitignored)
├── src/
│   ├── __init__.py
│   ├── schemas.py          # Pydantic models (FinancialMetric, RedFlag) & LangGraph State
│   ├── storage.py          # Disk-persisted Qdrant vector store & SQLite relational warehouse
│   ├── ingestion_agent.py  # Page-aware PDF parser, local embeddings & sample 10-K generator
│   ├── analysis_agents.py  # Stateful LangGraph pipeline (Ingestion -> Extraction -> Red Flag Audit)
│   ├── synthesis_agents.py # Multi-Company Comparison, Cited RAG Research & PDF Report Agent
│   └── app.py              # Interactive Streamlit Financial Intelligence Workspace
├── evals.py                # Automated KPI accuracy, risk recall & hallucination refusal suite
├── Dockerfile              # Containerized deployment configuration
├── requirements.txt        # Pinned Python dependencies
├── .env.example            # Environment variable template
└── README.md