import os
import json
import time
from datetime import datetime
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env if available
load_dotenv()

# Import project modules
from db.logger import init_db, log_run, get_all_runs, get_summary_stats, clear_logs
from ingestion.chunker import load_and_chunk_file, chunk_text
from ingestion.embedder import (
    add_documents_to_chroma,
    get_collection_stats,
    clear_collection,
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
)
from retrieval.retriever import retrieve_context, retrieve_with_metadata
from generation.llm_router import (
    run_llm,
    generate_synthetic_qa_pairs,
    LLM_REGISTRY,
    LLMResponse,
)
from evaluation.ragas_eval import score_run
from evaluation.cost_latency import compute_cost, get_pricing_table

# ---------------------------------------------------------------------------
# STREAMLIT PAGE SETUP & CUSTOM AESTHETICS (STUNNING MODERN UI)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Eval & LLM Benchmarking Platform",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern typography, glassmorphism cards, and sleek dark-mode accents
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    /* Top Hero Header Badge */
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15));
        border: 1px solid rgba(168, 85, 247, 0.3);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 500;
        color: #a855f7;
        margin-bottom: 12px;
    }
    
    /* Sleek Glassmorphism Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Score Pills and Metrics */
    .metric-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-right: 6px;
    }
    .pill-green { background: rgba(16, 185, 129, 0.18); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }
    .pill-blue { background: rgba(59, 130, 246, 0.18); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
    .pill-purple { background: rgba(139, 92, 246, 0.18); color: #c4b5fd; border: 1px solid rgba(139, 92, 246, 0.3); }
    .pill-orange { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .pill-red { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    
    /* Custom button hover styling */
    div[data-testid="stButton"] button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
    }
    
    /* Styled tabs */
    button[data-baseweb="tab"] {
        font-size: 1rem !important;
        font-weight: 500 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# INITIALIZATION & AUTO-SEEDING FOR FIRST LOAD
# ---------------------------------------------------------------------------
init_db()


@st.cache_resource(show_spinner=False)
def auto_seed_sample_document():
    """Seed ChromaDB with sample documentation if vector store is empty."""
    stats = get_collection_stats()
    if stats.get("total_chunks", 0) == 0:
        sample_path = os.path.join(
            os.path.dirname(__file__), "data", "uploads", "sample_rag_guide.md"
        )
        if os.path.exists(sample_path):
            docs = load_and_chunk_file(sample_path)
            add_documents_to_chroma(docs)


auto_seed_sample_document()

# ---------------------------------------------------------------------------
# SIDEBAR OBSERVABILITY STATUS & SETTINGS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px; border-radius: 12px; background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.3);">
            <h3 style="margin: 0; color: #818cf8;">⚡ AI Ops Copilot</h3>
            <p style="margin: 4px 0 0 0; font-size: 0.82rem; opacity: 0.8;">RAG Observability & LLM Evaluation Layer</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.subheader("🛠️ System Status")

    stats = get_collection_stats()
    total_chunks = stats.get("total_chunks", 0)
    db_df = get_all_runs()
    total_logs = len(db_df)

    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Vector Chunks", f"{total_chunks}")
    with col_b:
        st.metric("Logged Runs", f"{total_logs}")

    st.divider()
    st.subheader("⚙️ Evaluation Mode")
    use_fast_eval = st.toggle(
        "Fast Heuristic Eval Mode",
        value=True,
        help="Use fast deterministic lexical/semantic scoring without requiring OpenAI API quota for RAGAS judge.",
    )
    if use_fast_eval:
        st.caption("⚡ Using fast heuristic RAG scoring (no extra OpenAI API calls needed).")
    else:
        st.caption("🧠 Using RAGAS LLM Judge (requires OPENAI_API_KEY_EVAL or OPENAI_API_KEY).")

    st.divider()
    st.subheader("🔑 API Key Configuration")
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    st.write(
        f"• **Gemini Flash Lite**: {'✅ Ready' if gemini_key else '⚪ Optional (Mock mode available)'}"
    )
    st.write(
        f"• **OpenAI GPT-4.1 mini**: {'✅ Ready' if openai_key else '⚪ Optional (Mock mode available)'}"
    )
    st.write(
        f"• **Claude Haiku 4.5**: {'✅ Ready' if anthropic_key else '⚪ Optional (Mock mode available)'}"
    )
    st.write("• **Mock Demo LLM**: ✅ Built-in & Free")

    st.divider()
    st.caption("Platform MVP • LangChain • ChromaDB • RAGAS • Streamlit")


# ---------------------------------------------------------------------------
# MAIN HERO HEADER
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-badge">
        <span>✨ Multi-LLM Arena • Grounded Evaluation • Cost & Latency Tracking</span>
    </div>
    <h1 style="margin-bottom: 4px;">RAG Evaluation & LLM Benchmarking Platform</h1>
    <p style="font-size: 1.05rem; opacity: 0.85; margin-bottom: 24px;">
        Run identical queries and retrieved context across multiple LLMs. Automatically measure 
        <b>faithfulness</b>, <b>context precision/recall</b>, <b>answer relevancy</b>, <b>hallucination rate</b>, 
        <b>latency</b>, and <b>cost</b>.
    </p>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# TABS NAVIGATION
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "⚡ Live Multi-LLM Arena",
        "📊 Benchmark Comparison Table & Charts",
        "📁 Document Ingestion & Knowledge Base",
        "🧪 Synthetic Eval Dataset & Batch Runner",
        "📜 Run History & Observability Logs",
    ]
)

# ===========================================================================
# TAB 1: LIVE MULTI-LLM ARENA
# ===========================================================================
with tab1:
    st.subheader("Run a Question Against Multiple LLMs Simultaneously")

    # Load synthetic questions as quick-select options
    eval_json_path = os.path.join(
        os.path.dirname(__file__), "data", "eval_questions.json"
    )
    quick_questions = []
    if os.path.exists(eval_json_path):
        try:
            with open(eval_json_path, "r", encoding="utf-8") as f:
                data_items = json.load(f)
                quick_questions = [
                    f"{item['question']} ||| {item.get('ground_truth', '')}"
                    for item in data_items
                ]
        except Exception:
            pass

    col_q1, col_q2 = st.columns([3, 1])
    with col_q1:
        use_sample_q = st.selectbox(
            "Quick Select Sample Evaluation Question (or choose 'Custom Question'):",
            ["Custom Question"]
            + [q.split(" ||| ")[0] for q in quick_questions[:15]],
        )
        if use_sample_q == "Custom Question":
            user_query = st.text_input(
                "Enter your question for the RAG platform:",
                value="What are the five fundamental stages of a production RAG pipeline?",
            )
            ground_truth_input = st.text_input(
                "Optional Ground Truth (Correct Answer) for Recall scoring:",
                value="",
            )
        else:
            selected_idx = [
                q.split(" ||| ")[0] for q in quick_questions
            ].index(use_sample_q)
            user_query = use_sample_q
            ground_truth_input = (
                quick_questions[selected_idx].split(" ||| ")[1]
                if " ||| " in quick_questions[selected_idx]
                else ""
            )

    with col_q2:
        top_k_val = st.slider(
            "Top-K Retrieval Contexts:", min_value=1, max_value=6, value=3
        )

    st.write("**Select LLMs to Compare:**")
    m_cols = st.columns(4)
    with m_cols[0]:
        run_mock = st.checkbox(
            "Mock Demo LLM (Free/Offline)", value=True, key="chk_mock"
        )
    with m_cols[1]:
        run_gemini = st.checkbox(
            "Gemini 2.5 Flash-Lite", value=bool(gemini_key), key="chk_gem"
        )
    with m_cols[2]:
        run_gpt41 = st.checkbox(
            "OpenAI GPT-4.1 mini", value=bool(openai_key), key="chk_gpt"
        )
    with m_cols[3]:
        run_claude = st.checkbox(
            "Claude Haiku 4.5", value=bool(anthropic_key), key="chk_cla"
        )

    selected_models = []
    if run_mock:
        selected_models.append("mock-demo-llm")
    if run_gemini:
        selected_models.append("gemini-2.5-flash-lite")
    if run_gpt41:
        selected_models.append("gpt-4.1-mini")
    if run_claude:
        selected_models.append("claude-haiku-4.5")

    if st.button(
        "🚀 Execute Multi-LLM Evaluation Run",
        type="primary",
        width="stretch",
    ):
        if not user_query.strip():
            st.warning("Please enter a valid question.")
        elif not selected_models:
            st.warning("Please select at least one LLM model to run.")
        else:
            with st.spinner(
                f"Retrieving top {top_k_val} contexts and calling {len(selected_models)} LLM models..."
            ):
                # 1. Retrieve context
                retrieved_docs = retrieve_context(user_query, top_k=top_k_val)

                if not retrieved_docs:
                    st.warning(
                        "No documents retrieved! Using default general context."
                    )
                    retrieved_docs = [
                        "RAG Evaluation & LLM Benchmarking Platform measures faithfulness, precision, recall, and relevancy."
                    ]

                # Display retrieved context expander
                with st.expander(
                    f"🔍 View {len(retrieved_docs)} Retrieved Context Chunks from ChromaDB",
                    expanded=False,
                ):
                    for i, doc_text in enumerate(retrieved_docs):
                        st.markdown(
                            f"**Chunk #{i+1}:**\n```\n{doc_text}\n```"
                        )

                # 2. Run LLMs and display comparison cards
                if not selected_models:
                    st.warning("Please select at least one model.")
                    st.stop()
                res_cols = st.columns(len(selected_models))

                for idx, model_name in enumerate(selected_models):
                    with res_cols[idx]:
                        st.markdown(
                            f"<h3 style='color: #818cf8;'>🤖 {model_name}</h3>",
                            unsafe_allow_html=True,
                        )

                        llm_resp = run_llm(
                            model_name, user_query, retrieved_docs
                        )
                        cost_usd = compute_cost(
                            model_name,
                            llm_resp.tokens_in,
                            llm_resp.tokens_out,
                        )

                        # Evaluate with RAGAS / Heuristic
                        eval_metrics = score_run(
                            user_query,
                            llm_resp.answer,
                            retrieved_docs,
                            ground_truth=ground_truth_input,
                            use_fast_heuristic=use_fast_eval,
                        )

                        # Log run to SQLite
                        run_id = log_run(
                            query=user_query,
                            llm_name=model_name,
                            answer=llm_resp.answer,
                            retrieved_context=retrieved_docs,
                            metrics=eval_metrics,
                            latency_ms=llm_resp.latency_ms,
                            tokens_in=llm_resp.tokens_in,
                            tokens_out=llm_resp.tokens_out,
                            cost_usd=cost_usd,
                        )

                        # Display Glassmorphism Card with metrics
                        faith = eval_metrics["faithfulness"]
                        prec = eval_metrics["context_precision"]
                        recall = eval_metrics["context_recall"]
                        relev = eval_metrics["answer_relevancy"]
                        halluc = eval_metrics["hallucination_score"]

                        st.markdown(
                            f"""
                            <div class="glass-card">
                                <div style="margin-bottom: 12px;">
                                    <span class="metric-pill {'pill-green' if faith >= 0.8 else 'pill-orange' if faith >= 0.5 else 'pill-red'}">
                                        🛡️ Faithfulness: {faith:.2f}
                                    </span>
                                    <span class="metric-pill {'pill-red' if halluc >= 0.5 else 'pill-orange' if halluc >= 0.2 else 'pill-green'}">
                                        ⚠️ Hallucination: {halluc:.2f}
                                    </span>
                                </div>
                                <div style="margin-bottom: 12px;">
                                    <span class="metric-pill pill-blue">🎯 Precision: {prec:.2f}</span>
                                    <span class="metric-pill pill-purple">🔍 Recall: {recall:.2f}</span>
                                    <span class="metric-pill pill-blue">💡 Relevancy: {relev:.2f}</span>
                                </div>
                                <hr style="border-color: rgba(255,255,255,0.1); margin: 12px 0;">
                                <p style="font-size: 0.95rem; line-height: 1.5; color: #f3f4f6;">
                                    {llm_resp.answer}
                                </p>
                                <hr style="border-color: rgba(255,255,255,0.1); margin: 12px 0;">
                                <div style="font-size: 0.82rem; color: #9ca3af; display: flex; justify-content: space-between;">
                                    <span>⏱️ <b>{llm_resp.latency_ms} ms</b></span>
                                    <span>🪙 <b>{llm_resp.tokens_in + llm_resp.tokens_out} tokens</b></span>
                                    <span>💰 <b>${cost_usd:.5f}</b></span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                st.success(
                    "✅ Multi-LLM run completed and logged to SQLite database!"
                )


# ===========================================================================
# TAB 2: LLM BENCHMARK COMPARISON TABLE & CHARTS
# ===========================================================================
with tab2:
    st.subheader("📈 Aggregated LLM Performance & Quality Benchmarks")

    df_summary = get_summary_stats()

    if df_summary.empty:
        st.info(
            "No evaluation runs logged yet! Go to Tab 1 to run queries or Tab 4 to run an automated batch."
        )
    else:
        # Display summary leaderboard table
        st.markdown(
            "**Model Leaderboard (Average Metrics Across All Logged Queries)**"
        )

        display_df = df_summary.rename(
            columns={
                "llm_name": "LLM Model",
                "runs": "Runs",
                "avg_faithfulness": "Avg Faithfulness",
                "avg_context_precision": "Avg Context Precision",
                "avg_context_recall": "Avg Context Recall",
                "avg_answer_relevancy": "Avg Answer Relevancy",
                "avg_hallucination": "Avg Hallucination Rate",
                "avg_latency_ms": "Avg Latency (ms)",
                "avg_cost_usd": "Avg Cost / Run ($)",
                "total_cost_usd": "Total Spend ($)",
            }
        )

        st.dataframe(
            display_df.style.format(
                {
                    "Avg Faithfulness": "{:.3f}",
                    "Avg Context Precision": "{:.3f}",
                    "Avg Context Recall": "{:.3f}",
                    "Avg Answer Relevancy": "{:.3f}",
                    "Avg Hallucination Rate": "{:.3f}",
                    "Avg Latency (ms)": "{:.0f}",
                    "Avg Cost / Run ($)": "${:.6f}",
                    "Total Spend ($)": "${:.5f}",
                }
            ),
            width="stretch",
        )

        st.write("")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # 1. Bar chart of Faithfulness vs Hallucination
            fig_faith = px.bar(
                df_summary,
                x="llm_name",
                y=["avg_faithfulness", "avg_hallucination"],
                title="<b>Avg Faithfulness vs. Hallucination Rate by Model</b>",
                labels={
                    "value": "Score (0.0 - 1.0)",
                    "llm_name": "Model",
                    "variable": "Metric",
                },
                barmode="group",
                color_discrete_sequence=["#10b981", "#ef4444"],
                template="plotly_dark",
            )
            fig_faith.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend_title_text="",
            )
            st.plotly_chart(fig_faith, width="stretch")

            # 3. Bar chart of Average Latency
            fig_lat = px.bar(
                df_summary,
                x="llm_name",
                y="avg_latency_ms",
                title="<b>Average Response Latency (ms) by Model</b>",
                labels={"avg_latency_ms": "Latency (ms)", "llm_name": "Model"},
                color="avg_latency_ms",
                color_continuous_scale="Blues",
                template="plotly_dark",
            )
            fig_lat.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_lat, width="stretch")

        with chart_col2:
            # 2. Spider / Radar Chart of Quality Dimensions
            categories = [
                "Faithfulness",
                "Precision",
                "Recall",
                "Relevancy",
                "Faithfulness",
            ]
            fig_radar = go.Figure()
            colors = [
                "#8b5cf6",
                "#06b6d4",
                "#10b981",
                "#f59e0b",
                "#ec4899",
            ]

            for i, row in df_summary.iterrows():
                vals = [
                    row["avg_faithfulness"],
                    row["avg_context_precision"],
                    row["avg_context_recall"],
                    row["avg_answer_relevancy"],
                    row["avg_faithfulness"],
                ]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals,
                        theta=categories,
                        fill="toself",
                        name=row["llm_name"],
                        line=dict(color=colors[i % len(colors)]),
                    )
                )

            fig_radar.update_layout(
                title="<b>Multi-Dimensional Quality Radar Comparison</b>",
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1.0],
                        gridcolor="rgba(255,255,255,0.1)",
                    ),
                    bgcolor="rgba(0,0,0,0)",
                ),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_radar, width="stretch")

            # 4. Scatter Plot: Quality vs Latency vs Cost
            fig_scatter = px.scatter(
                df_summary,
                x="avg_latency_ms",
                y="avg_faithfulness",
                size="runs",
                color="llm_name",
                title="<b>Quality vs. Latency Trade-Off (Size = Run Count)</b>",
                labels={
                    "avg_latency_ms": "Average Latency (ms)",
                    "avg_faithfulness": "Average Faithfulness",
                },
                template="plotly_dark",
            )
            fig_scatter.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_scatter, width="stretch")


# ===========================================================================
# TAB 3: DOCUMENT INGESTION & VECTOR DB MANAGER
# ===========================================================================
with tab3:
    st.subheader("📁 Ingest & Index Source Documents into Local ChromaDB")
    st.write(
        "Upload any `.pdf`, `.md`, or `.txt` file to automatically split into chunks and index "
        "using local `sentence-transformers` embeddings."
    )

    col_up1, col_up2 = st.columns([2, 1])

    with col_up1:
        uploaded_file = st.file_uploader(
            "Select Document File (.pdf, .md, .txt)",
            type=["pdf", "md", "txt"],
        )
        c_size = st.number_input(
            "Chunk Size (characters):",
            min_value=100,
            max_value=2000,
            value=500,
            step=50,
        )
        c_overlap = st.number_input(
            "Chunk Overlap (characters):",
            min_value=0,
            max_value=300,
            value=50,
            step=10,
        )

        if uploaded_file is not None:
            # Save temporary copy in data/uploads
            upload_dir = os.path.join(
                os.path.dirname(__file__), "data", "uploads"
            )
            os.makedirs(upload_dir, exist_ok=True)
            file_path = os.path.join(upload_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Preview chunking
            docs = load_and_chunk_file(
                file_path, chunk_size=c_size, chunk_overlap=c_overlap
            )
            st.info(
                f"📄 Parsed **{uploaded_file.name}** into **{len(docs)}** document chunks."
            )

            if st.button(
                f"📥 Index {len(docs)} Chunks into ChromaDB", type="primary"
            ):
                with st.spinner("Embedding and storing vector chunks..."):
                    added = add_documents_to_chroma(docs)
                st.success(
                    f"✅ Successfully indexed **{added}** chunks into ChromaDB!"
                )
                st.rerun()

    with col_up2:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="color: #60a5fa; margin-top: 0;">🗄️ Vector Store Health</h4>
            """,
            unsafe_allow_html=True,
        )

        current_stats = get_collection_stats()
        st.write(
            f"• **Collection Name**: `{current_stats.get('collection_name')}`"
        )
        st.write(f"• **Total Chunks**: **{current_stats.get('total_chunks')}**")
        st.write(
            f"• **Embedding Model**: `{current_stats.get('embedding_model')}`"
        )
        st.write(f"• **Status**: `{current_stats.get('status')}`")

        if st.button("🗑️ Clear & Reset Vector DB", width="stretch"):
            clear_collection()
            st.warning("ChromaDB vector store cleared.")
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# ===========================================================================
# TAB 4: SYNTHETIC EVAL DATASET & BATCH RUNNER
# ===========================================================================
with tab4:
    st.subheader("🧪 Synthetic Evaluation Dataset & Batch Benchmarker")
    st.write(
        "Generate or preview synthetic Q&A pairs from your uploaded knowledge base, then run "
        "automated multi-model batch evaluations."
    )

    col_s1, col_s2 = st.columns([2, 1])
    eval_json_path = os.path.join(
        os.path.dirname(__file__), "data", "eval_questions.json"
    )

    with col_s2:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="color: #c4b5fd; margin-top: 0;">⚡ Run Batch Evaluation</h4>
                <p style="font-size: 0.85rem; opacity: 0.8;">
                    Automatically run a subset of questions across your selected models to populate leaderboard statistics.
                </p>
            """,
            unsafe_allow_html=True,
        )

        batch_size = st.slider(
            "Number of Questions to Benchmark:", 2, 20, 5
        )
        b_mock = st.checkbox(
            "Include Mock Demo LLM", value=True, key="b_mock"
        )
        b_gemini = st.checkbox(
            "Include Gemini Flash-Lite", value=bool(gemini_key), key="b_gem"
        )
        b_gpt41 = st.checkbox(
            "Include GPT-4.1 mini", value=bool(openai_key), key="b_gpt"
        )
        b_claude = st.checkbox(
            "Include Claude Haiku 4.5",
            value=bool(anthropic_key),
            key="b_cla",
        )

        batch_models = []
        if b_mock:
            batch_models.append("mock-demo-llm")
        if b_gemini:
            batch_models.append("gemini-2.5-flash-lite")
        if b_gpt41:
            batch_models.append("gpt-4.1-mini")
        if b_claude:
            batch_models.append("claude-haiku-4.5")

        if st.button(
            "🚀 Start Batch Benchmark Run",
            type="primary",
            width="stretch",
        ):
            if not batch_models:
                st.warning("Select at least one model!")
            elif not os.path.exists(eval_json_path):
                st.error("No eval_questions.json found!")
            else:
                with open(eval_json_path, "r", encoding="utf-8") as f:
                    qa_items = json.load(f)[:batch_size]

                progress_bar = st.progress(0)
                status_text = st.empty()
                total_runs = len(qa_items) * len(batch_models)
                completed = 0

                for q_idx, item in enumerate(qa_items):
                    q_text = item["question"]
                    gt_text = item.get("ground_truth", "")

                    retrieved = retrieve_context(q_text, top_k=3)
                    
                    if not retrieved:
                        retrieved = [
                            "No relevant context found in the vector database."
                        ]

                    for m_name in batch_models:
                        status_text.text(
                            f"Running Q{q_idx+1}/{len(qa_items)} on {m_name}..."
                        )
                        llm_res = run_llm(m_name, q_text, retrieved)
                        c_usd = compute_cost(
                            m_name, llm_res.tokens_in, llm_res.tokens_out
                        )
                        metrics = score_run(
                            q_text,
                            llm_res.answer,
                            retrieved,
                            ground_truth=gt_text,
                            use_fast_heuristic=use_fast_eval,
                        )
                        log_run(
                            query=q_text,
                            llm_name=m_name,
                            answer=llm_res.answer,
                            retrieved_context=retrieved,
                            metrics=metrics,
                            latency_ms=llm_res.latency_ms,
                            tokens_in=llm_res.tokens_in,
                            tokens_out=llm_res.tokens_out,
                            cost_usd=c_usd,
                        )
                        completed += 1
                        progress_bar.progress(completed / total_runs)

                status_text.text("✅ Batch benchmarking completed!")
                st.success(
                    f"Logged {completed} benchmark runs to SQLite database!"
                )
                time.sleep(1)
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    with col_s1:
        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
            st.write(f"**Loaded {len(eval_data)} Synthetic Q&A Eval Pairs:**")
            st.dataframe(pd.DataFrame(eval_data), width="stretch")
        else:
            st.warning("No synthetic evaluation questions dataset found.")

        st.write("---")
        st.write("**Generate New Synthetic Q&A Pairs from Sample Doc**")
        if st.button("✨ Auto-Generate 5 New Synthetic Eval Pairs"):
            sample_path = os.path.join(
                os.path.dirname(__file__),
                "data",
                "uploads",
                "sample_rag_guide.md",
            )
            if os.path.exists(sample_path):
                with open(sample_path, "r", encoding="utf-8") as f:
                    doc_text = f.read()
                with st.spinner("Generating Q&A pairs via synthetic engine..."):
                    new_pairs = generate_synthetic_qa_pairs(
                        doc_text, num_pairs=5
                    )
                    # Save to eval_questions.json
                    with open(eval_json_path, "w", encoding="utf-8") as f:
                        json.dump(new_pairs, f, indent=2)
                st.success("✅ Created new synthetic Q&A evaluation dataset!")
                st.rerun()


# ===========================================================================
# TAB 5: RUN HISTORY & OBSERVABILITY LOGS
# ===========================================================================
with tab5:
    st.subheader("📜 Complete SQL Query Run History & Audit Logs")

    df_logs = get_all_runs()

    if df_logs.empty:
        st.info("No records in SQLite database yet.")
    else:
        col_f1, col_f2 = st.columns([2, 1])
        with col_f1:
            models_list = ["All Models"] + sorted(
                df_logs["llm_name"].unique().tolist()
            )
            selected_filter = st.selectbox(
                "Filter by LLM Model:", models_list
            )
        with col_f2:
            search_query = st.text_input("🔍 Search query text:", "")

        filtered_df = df_logs.copy()
        if selected_filter != "All Models":
            filtered_df = filtered_df[
                filtered_df["llm_name"] == selected_filter
            ]
        if search_query.strip():
            filtered_df = filtered_df[
                filtered_df["query"].str.contains(
                    search_query,
                    case=False,
                    na=False,
                )
            ]

        st.dataframe(
            filtered_df[
                [
                    "id",
                    "timestamp",
                    "llm_name",
                    "query",
                    "faithfulness",
                    "context_precision",
                    "context_recall",
                    "answer_relevancy",
                    "hallucination_score",
                    "latency_ms",
                    "cost_usd",
                ]
            ].style.format(
                {
                    "faithfulness": "{:.2f}",
                    "context_precision": "{:.2f}",
                    "context_recall": "{:.2f}",
                    "answer_relevancy": "{:.2f}",
                    "hallucination_score": "{:.2f}",
                    "cost_usd": "${:.6f}",
                }
            ),
            width="stretch",
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Logs to CSV",
                data=csv_data,
                file_name="rag_eval_logs.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col2:
            if st.button(
                "🗑️ Clear All SQL Logs",
                type="secondary",
                width="stretch",
            ):
                clear_logs()
                st.warning("Cleared SQLite query_runs table.")
                st.rerun()
