from typing import List, Optional, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field


class FinancialMetric(BaseModel):
    """Structured financial KPI extracted with exact source grounding."""
    company_name: str = Field(description="Legal or commonly used company name")
    fiscal_year: str = Field(description="Fiscal period, e.g., FY2025 or FY2026")
    metric_name: str = Field(
        description="Standardized KPI name: Revenue, EBITDA, Net Income, Net Debt, Operating Margin, or Free Cash Flow"
    )
    value: float = Field(description="Normalized numeric value in USD Millions")
    unit: str = Field(default="USD Millions", description="Normalized unit")
    page_number: int = Field(description="Exact 1-indexed page number where the metric appears")
    source_quote: str = Field(description="Short verbatim snippet from the filing proving the number")


class ExtractionOutput(BaseModel):
    metrics: List[FinancialMetric] = Field(default_factory=list)


class RedFlag(BaseModel):
    """Quantitative or qualitative financial risk identified by the Red Flag Auditor."""
    company_name: str = Field(description="Company associated with this risk")
    fiscal_year: str = Field(description="Fiscal period")
    category: Literal["Liquidity & Debt", "Margin Compression", "Legal & Regulatory", "Governance & Audit"]
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    title: str = Field(description="Short risk headline")
    evidence: str = Field(description="Detailed explanation grounded strictly in filing text or numbers")
    page_number: int = Field(description="Exact 1-indexed page number citing the risk")


class RedFlagOutput(BaseModel):
    red_flags: List[RedFlag] = Field(default_factory=list)


class FinSightGraphState(TypedDict):
    """Shared state passed across LangGraph nodes during document ingestion & analysis."""
    file_path: str
    company_name: str
    fiscal_year: str
    raw_pages: List[dict]
    chunks_indexed: int
    extracted_metrics: List[dict]
    red_flags: List[dict]
    status_log: List[str]
    error: Optional[str]