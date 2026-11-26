import os
import sqlite3
from typing import List, Dict, Any
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
SQLITE_PATH = os.path.join(DATA_DIR, "finsight_warehouse.db")
QDRANT_PATH = os.path.join(DATA_DIR, "qdrant_storage")
COLLECTION_NAME = "financial_filings"
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 dimension

_qdrant_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Returns a singleton local disk-persisted Qdrant client."""
    global _qdrant_client
    os.makedirs(QDRANT_PATH, exist_ok=True)
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(path=QDRANT_PATH)

    existing = [c.name for c in _qdrant_client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        _qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    return _qdrant_client


def init_sqlite_db() -> None:
    """Initializes relational tables for structured financial KPIs and Red Flags."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS financial_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_name TEXT NOT NULL,
            fiscal_year TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            value REAL NOT NULL,
            unit TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            source_quote TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS red_flags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_name TEXT NOT NULL,
            fiscal_year TEXT NOT NULL,
            category TEXT NOT NULL,
            severity TEXT NOT NULL,
            title TEXT NOT NULL,
            evidence TEXT NOT NULL,
            page_number INTEGER NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def clear_company_records(company_name: str, fiscal_year: str) -> None:
    """Idempotently removes prior records for a company/year before re-ingesting."""
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_PATH)
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM financial_metrics WHERE company_name = ? AND fiscal_year = ?",
        (company_name, fiscal_year),
    )
    cur.execute(
        "DELETE FROM red_flags WHERE company_name = ? AND fiscal_year = ?",
        (company_name, fiscal_year),
    )
    conn.commit()
    conn.close()


def save_metrics(metrics: List[Dict[str, Any]]) -> None:
    init_sqlite_db()
    if not metrics:
        return
    conn = sqlite3.connect(SQLITE_PATH)
    cur = conn.cursor()
    cur.executemany(
        """
        INSERT INTO financial_metrics
        (company_name, fiscal_year, metric_name, value, unit, page_number, source_quote)
        VALUES (:company_name, :fiscal_year, :metric_name, :value, :unit, :page_number, :source_quote)
        """,
        metrics,
    )
    conn.commit()
    conn.close()


def save_red_flags(flags: List[Dict[str, Any]]) -> None:
    init_sqlite_db()
    if not flags:
        return
    conn = sqlite3.connect(SQLITE_PATH)
    cur = conn.cursor()
    cur.executemany(
        """
        INSERT INTO red_flags
        (company_name, fiscal_year, category, severity, title, evidence, page_number)
        VALUES (:company_name, :fiscal_year, :category, :severity, :title, :evidence, :page_number)
        """,
        flags,
    )
    conn.commit()
    conn.close()


def load_all_metrics_df() -> pd.DataFrame:
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_PATH)
    df = pd.read_sql_query("SELECT * FROM financial_metrics ORDER BY company_name, fiscal_year, metric_name", conn)
    conn.close()
    return df


def load_all_red_flags_df() -> pd.DataFrame:
    init_sqlite_db()
    conn = sqlite3.connect(SQLITE_PATH)
    df = pd.read_sql_query(
        """
        SELECT * FROM red_flags
        ORDER BY CASE severity WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END, company_name
        """,
        conn,
    )
    conn.close()
    return df


def upsert_document_chunks(points: List[PointStruct]) -> None:
    client = get_qdrant_client()
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)


def search_similar_chunks(query_vector: List[float], top_k: int = 5, company_filter: str | None = None) -> List[Dict[str, Any]]:
    client = get_qdrant_client()
    q_filter = None
    if company_filter and company_filter != "All Companies":
        q_filter = Filter(
            must=[FieldCondition(key="company_name", match=MatchValue(value=company_filter))]
        )

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    ).points

    return [
        {
            "score": round(hit.score, 4),
            "company_name": hit.payload.get("company_name"),
            "fiscal_year": hit.payload.get("fiscal_year"),
            "page_number": hit.payload.get("page_number"),
            "text": hit.payload.get("text"),
        }
        for hit in hits
    ]


if __name__ == "__main__":
    init_sqlite_db()
    get_qdrant_client()
    print("SQLite warehouse & Qdrant local vector store initialized successfully!")