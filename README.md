# RAG Evaluation & LLM Benchmarking Platform — MVP

An end-to-end **RAG Evaluation and Observability Platform** that benchmarks multiple Large Language Models (LLMs) on identical queries and retrieved context chunks, automatically scoring answers for **faithfulness**, **context precision**, **context recall**, **answer relevancy**, **hallucination rate**, **latency**, and **token cost**.

---

## 🏛️ System Architecture

```
Upload PDFs / MD / TXT
       ↓
Chunking (RecursiveCharacterTextSplitter)
       ↓
Vector Embeddings (sentence-transformers / all-MiniLM-L6-v2)
       ↓
ChromaDB (Local Vector Store with HNSW Index)
       ↓
Top-K Similarity Retrieval
       ↓
LLM Router  →  Runs identical query + context across 2–4 LLMs simultaneously
       ↓
RAGAS Evaluation & Heuristic Fallback Engine
       ↓
Observability Logger  →  SQLite (cost_usd, latency_ms, tokens_in/out, scores)
       ↓
Streamlit Dashboard  →  Leaderboards, Radar Charts, Scatter Plots & Log History
```

---

## 🚀 Key Features

1. **Multi-LLM Benchmarking Arena**:
   - Compare **Google Gemini 2.5 Flash-Lite**, **OpenAI GPT-4.1 mini**, **Anthropic Claude Haiku 4.5**, and a built-in **Mock Demo LLM** side-by-side on identical queries.
2. **Automated Quality & Groundedness Scoring**:
   - **Faithfulness**: Proportion of claims in the generated answer supported by retrieved context.
   - **Context Precision**: Relevance of top-ranked context chunks to the query.
   - **Context Recall**: Coverage of required facts in the retrieved chunks.
   - **Answer Relevancy**: Directness of the response to the user's question.
   - **Hallucination Rate**: Inverse faithfulness proxy for risk monitoring.
3. **Enterprise Observability & Cost Accounting**:
   - Logs timestamp, query, response, retrieved context, execution latency in milliseconds, token usage, and USD cost per query to a persistent **SQLite** database (`db/eval.db`).
4. **Interactive Streamlit Dashboard**:
   - Custom modern UI with glassmorphism cards, interactive Plotly charts (radar quality charts, latency bar charts, faithfulness vs. latency trade-off scatter plots), and downloadable CSV audit history.
5. **Synthetic Eval Dataset Generator**:
   - Auto-generate synthetic Q&A evaluation datasets from your own uploaded documents and run automated batch benchmarks across selected LLMs.

---

## 🛠️ Tech Stack

| Component | Technology | Description |
|---|---|---|
| **Dashboard UI** | **Streamlit** + **Plotly** | Responsive multi-tab visual analytics & live comparison arena |
| **RAG Framework** | **LangChain** | Document ingestion, text splitting, and retrieval pipelines |
| **Vector Database** | **ChromaDB** | Local persistent vector store (`data/chroma_db`) |
| **Embeddings** | **sentence-transformers** | Local, zero-cost `all-MiniLM-L6-v2` (384-dim) embeddings |
| **Evaluation Engine** | **RAGAS** + **Heuristic Fallback** | Hybrid automated quality scoring with offline resilience |
| **Observability DB** | **SQLite** | Zero-config database (`db/eval.db`) for run histories |

---

## 📦 Quickstart Setup

### 1. Create & Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
*(Optional)* Add your API keys in `.env` to test real provider endpoints:
```ini
GEMINI_API_KEY=your_gemini_key_here
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
```
> **Note:** You can run the entire platform immediately without any API keys using the built-in **Mock Demo LLM** mode!

### 4. Launch the Dashboard
```bash
streamlit run app.py
```

---

## 📂 Repository Structure

```
rag-eval-platform/
├── app.py                     # Streamlit dashboard & main UI entry point
├── ingestion/
│   ├── chunker.py             # Multi-format document parser & chunker (PDF, MD, TXT)
│   └── embedder.py            # Sentence-transformers embedding & ChromaDB indexing
├── retrieval/
│   └── retriever.py           # Top-K vector similarity search & metadata retrieval
├── generation/
│   └── llm_router.py          # Uniform interface across Gemini, OpenAI, Claude, and Mock
├── evaluation/
│   ├── ragas_eval.py          # RAGAS metrics with automatic heuristic fallback
│   └── cost_latency.py        # Token pricing tables & USD cost accounting
├── db/
│   ├── schema.sql             # SQLite schema for observability logging
│   └── logger.py              # Database wrappers & aggregation utilities
├── data/
│   ├── uploads/               # User-uploaded source documents
│   └── eval_questions.json    # Synthetic Q&A evaluation dataset
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## 💼 Portfolio & Resume Bullets

- Built a production RAG evaluation and observability platform benchmarking multiple Large Language Models on **faithfulness**, **context precision/recall**, and **answer relevancy** using **RAGAS** and custom lexical evaluators.
- Designed a **Streamlit + SQLite** observability dashboard surfacing automated hallucination rates, latency trade-offs, and per-token cost accounting across synthetic evaluation datasets.
