-- db/schema.sql
CREATE TABLE IF NOT EXISTS query_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    query TEXT NOT NULL,
    llm_name TEXT NOT NULL,
    answer TEXT,
    retrieved_context TEXT,
    faithfulness REAL,
    context_precision REAL,
    context_recall REAL,
    answer_relevancy REAL,
    hallucination_score REAL,
    latency_ms INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost_usd REAL
);
