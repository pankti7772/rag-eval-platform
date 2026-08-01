# Complete Guide to RAG Architecture & LLM Observability

## 1. Introduction to Retrieval-Augmented Generation (RAG)
Retrieval-Augmented Generation (RAG) is a modern AI architecture that enhances Large Language Models (LLMs) by integrating external domain-specific knowledge bases. When a user submits a query, a retrieval system searches a vector store for relevant document chunks and appends them to the LLM prompt. This reduces hallucinations and ensures the model provides accurate, factual answers grounded in verified documentation.

## 2. Core Components of a RAG Pipeline
A production RAG pipeline consists of five fundamental stages:
- **Document Ingestion**: Parsing source documents in formats such as PDF, Markdown, or HTML.
- **Chunking Strategy**: Splitting large texts into smaller, overlapping segments using techniques like Recursive Character Splitting. Standard chunk size is typically 500 characters with an overlap of 50 to preserve context continuity.
- **Vector Embeddings**: Converting text chunks into high-dimensional numerical vectors. Popular open-source embedding models include sentence-transformers (such as all-MiniLM-L6-v2, which produces 384-dimensional vectors).
- **Vector Database**: Storing and indexing embeddings for fast similarity search. Local databases like ChromaDB use HNSW (Hierarchical Navigable Small World) algorithms with cosine distance metric.
- **Top-K Retrieval**: Finding the k most similar document chunks to the user's query embedding, typically setting K between 3 and 5.

## 3. Why RAG Evaluation is Critical
Without systematic evaluation, it is impossible to know whether an LLM is answering faithfully or hallucinating facts. Engineering teams must measure four primary quality metrics defined by the RAGAS framework:
- **Faithfulness**: Measures whether every claim in the generated answer is directly supported by the retrieved context. A low faithfulness score indicates hallucination.
- **Context Precision**: Evaluates whether the top-ranked retrieved context chunks are genuinely relevant to the user query.
- **Context Recall**: Measures how well the retrieved context covers the information needed to answer the ground truth answer.
- **Answer Relevancy**: assesses how directly the model's answer addresses the user's original question without extraneous fluff.

## 4. LLM Model Selection & Cost Optimization
Selecting an LLM for RAG involves balancing intelligence, response latency, and token cost. Modern lightweight models offer exceptional value:
- **Google Gemini 2.5 Flash-Lite**: Very economical at $0.10 per million input tokens and $0.40 per million output tokens, offering fast latency and high throughput.
- **OpenAI GPT-4.1 mini**: High reasoning performance at $0.40 per million input tokens and $1.60 per million output tokens.
- **Anthropic Claude Haiku 4.5**: Excellent instruction-following capabilities priced at $1.00 per million input tokens and $5.00 per million output tokens.

## 5. Enterprise Observability & Logging
Operating RAG pipelines in production requires continuous logging of every inference call. Key observability signals include query latency in milliseconds, token usage counts, USD cost per run, and automated evaluation metrics stored in SQL or data warehouses for trend analysis and drift detection.
