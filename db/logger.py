import sqlite3
import json
import os
from datetime import datetime
import pandas as pd

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "eval.db")
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "schema.sql")


def init_db(db_path: str = DEFAULT_DB_PATH):
    """Initialize SQLite database with required schema."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()


def log_run(
    query: str,
    llm_name: str,
    answer: str,
    retrieved_context: list[str],
    metrics: dict,
    latency_ms: int,
    tokens_in: int,
    tokens_out: int,
    cost_usd: float,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Log a single LLM evaluation run into SQLite and return the new row ID."""
    init_db(db_path)
    timestamp = datetime.utcnow().isoformat()
    context_str = json.dumps(retrieved_context, ensure_ascii=False)

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO query_runs (
                timestamp, query, llm_name, answer, retrieved_context,
                faithfulness, context_precision, context_recall,
                answer_relevancy, hallucination_score, latency_ms,
                tokens_in, tokens_out, cost_usd
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                query,
                llm_name,
                answer,
                context_str,
                metrics.get("faithfulness", 0.0),
                metrics.get("context_precision", 0.0),
                metrics.get("context_recall", 0.0),
                metrics.get("answer_relevancy", 0.0),
                metrics.get("hallucination_score", 0.0),
                latency_ms,
                tokens_in,
                tokens_out,
                cost_usd,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_all_runs(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Retrieve all logged query runs as a Pandas DataFrame."""
    if not os.path.exists(db_path):
        init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql("SELECT * FROM query_runs ORDER BY id DESC", conn)
        return df
    finally:
        conn.close()


def clear_logs(db_path: str = DEFAULT_DB_PATH):
    """Clear all records from query_runs table."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM query_runs")
        conn.commit()
    finally:
        conn.close()


def get_summary_stats(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return aggregated benchmark metrics per LLM model."""
    df = get_all_runs(db_path)
    if df.empty:
        return pd.DataFrame()

    agg = (
        df.groupby("llm_name")
        .agg(
            runs=("id", "count"),
            avg_faithfulness=("faithfulness", "mean"),
            avg_context_precision=("context_precision", "mean"),
            avg_context_recall=("context_recall", "mean"),
            avg_answer_relevancy=("answer_relevancy", "mean"),
            avg_hallucination=("hallucination_score", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
            avg_cost_usd=("cost_usd", "mean"),
            total_cost_usd=("cost_usd", "sum"),
        )
        .reset_index()
    )
    return agg
