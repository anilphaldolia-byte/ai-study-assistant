import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from rag_engine import (
    build_or_load_rag_store,
    prepare_query_context,
    generate_viva_question,
    grade_viva_answer,
    run_rag_evaluation,
)

load_dotenv()

st.set_page_config(
    page_title="AI Study Assistant (Hybrid RAG v3)",
    page_icon="📚",
    layout="wide",
)

# Session State Initialization
for key, default in {
    "messages": [],
    "rag_store": None,
    "processed_files": [],
    "quick_prompt": None,
    "quiz_item": None,
    "quiz_feedback": None,
    "eval_results": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Resolve API Key
default_api_key = os.getenv("GOOGLE_API_KEY", "")
if not default_api_key:
    try:
        default_api_key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        default_api_key = ""

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📚 Study Material Setup")
    st.caption("Two-Stage Hybrid RAG • Query Rewriting • LLM-as-a-Judge")

    if default_api_key:
        api_key = default_api_key
        st.success("Gemini API Key loaded")
    else:
        api_key = st.text_input(
            "Enter Google Gemini API Key",
            type="password",
            placeholder="AIzaSy...",
        )

    uploaded_pdfs = st.file_uploader(
        "Upload PDF Notes (1 or multiple)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process & Index PDFs", type="primary", use_container_width=True):
        if not api_key:
            st.error("Kripya apni Google Gemini API Key daalein.")
        elif not uploaded_pdfs:
            st.warning("Pehle kam se kam ek PDF file upload karein.")
        else:
            try:
                with st.spinner("Indexing notes (checking SHA-256 cache)..."):
                    store, page_count, cache_hit = build_or_load_rag_store(
                        uploaded_pdfs, api_key=api_key
                    )
                    st.session_state.rag_store = store
                    st.session_state.processed_files = [pdf.name for pdf in uploaded_pdfs]
                    st.session_state.messages = []
                    st.session_state.quiz_item = None
                    st.session_state.quiz_feedback = None
                    st.session_state.eval_results = None

                if cache_hit:
                    st.success(f"⚡ Instant Cache Hit! {page_count} pages 0.1s mein load ho gaye.")
                else:
                    st.success(f"✅ Indexed {page_count} pages & saved to disk cache!")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.subheader("Retrieval Settings")
    use_reranker = st.toggle(
        "Enable 2-Stage LLM Re-ranking",
        value=True,
        help="Stage 1 retrieves top-8 chunks via Hybrid Search; Stage 2 re-ranks and filters top-4.",
    )

    if st.session_state.processed_files:
        st.divider()
        st.subheader("Active Documents")
        for fname in st.session_state.processed_files:
            st.markdown(f"- `{fname}`")

        st.subheader("1-Click Study Actions")
        if st.button("Summarize Key Concepts", use_container_width=True):
            st.session_state.quick_prompt = (
                "Summarize the core topics, methodology, and key findings from these notes in bullet points."
            )
        if st.button("Extract Formulas & Metrics", use_container_width=True):
            st.session_state.quick_prompt = (
                "List all important mathematical formulas, algorithms, or numerical metrics mentioned in the document."
            )
        if st.button("Compare Key Concepts", use_container_width=True):
            st.session_state.quick_prompt = (
                "Create a structured comparison table of the main algorithms or concepts discussed in these notes."
            )

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------- MAIN WORKSPACE ----------------
st.title("AI Study Assistant — Production RAG v3")
st.caption(
    "Query Rewriting • Hybrid Search (Dense + BM25 RRF) • 2-Stage Re-ranking • RAG Evaluation Suite"
)

if not st.session_state.rag_store:
    st.info(
        "👈 Left sidebar se apni PDFs upload karein aur **'Process & Index PDFs'** dabayein."
    )
else:
    tab_chat, tab_quiz, tab_eval = st.tabs(
        [
            "💬 Study Chat (2-Stage RAG)",
            "🎯 Interactive Viva & Quiz",
            "📊 RAG Evaluation Benchmark",
        ]
    )

    # ---------------- TAB 1: STUDY CHAT ----------------
    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg.get("rewritten"):
                    st.caption(f"🔍 Standalone Search Query: *{msg['rewritten']}*")
                st.markdown(msg["content"])
                if msg.get("meta"):
                    st.caption(msg["meta"])
                if msg.get("sources"):
                    with st.expander("View Source Citations"):
                        for src in msg["sources"]:
                            st.markdown(f"- **{src}**")

        user_query = st.chat_input("Apne uploaded notes se koi bhi sawal poochein...")
        if st.session_state.quick_prompt:
            user_query = st.session_state.quick_prompt
            st.session_state.quick_prompt = None

        if user_query:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                try:
                    token_stream, sources, telemetry = prepare_query_context(
                        question=user_query,
                        store=st.session_state.rag_store,
                        chat_history=st.session_state.messages[:-1],
                        use_reranker=use_reranker,
                        api_key=api_key,
                    )

                    if telemetry["rewritten_query"]:
                        st.caption(f"🔍 Standalone Search Query: *{telemetry['rewritten_query']}*")

                    full_answer = st.write_stream(token_stream)

                    if telemetry["reranked"]:
                        meta_line = (
                            f"⚡ Hybrid Search (Top-8): {telemetry['retrieval_ms']} ms | "
                            f"🎯 Re-ranker (Top-4): {telemetry['rerank_ms']} ms | "
                            f"📄 {len(sources)} Source(s)"
                        )
                    else:
                        meta_line = (
                            f"⚡ Hybrid Search (Top-4): {telemetry['retrieval_ms']} ms | "
                            f"📄 {len(sources)} Source(s)"
                        )
                    st.caption(meta_line)

                    if sources:
                        with st.expander("View Source Citations"):
                            for src in sources:
                                st.markdown(f"- **{src}**")

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": full_answer,
                            "sources": sources,
                            "meta": meta_line,
                            "rewritten": telemetry["rewritten_query"],
                        }
                    )
                except Exception as e:
                    st.error(f"Error: {e}")

    # ---------------- TAB 2: INTERACTIVE VIVA & QUIZ ----------------
    with tab_quiz:
        st.subheader("Test Your Exam Readiness")
        st.markdown(
            "App aapke notes se sawal poochega aur aapke jawab ko **10 marks** mein evaluate karega."
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            difficulty = st.selectbox(
                "Question Level",
                [
                    "Conceptual & Definition",
                    "Mathematical Formula & Derivation",
                    "Tricky Viva Application",
                ],
            )
        with col2:
            st.write("")
            st.write("")
            if st.button("Generate New Question", type="primary", use_container_width=True):
                with st.spinner("Notes se question banaya ja raha hai..."):
                    st.session_state.quiz_item = generate_viva_question(
                        st.session_state.rag_store, difficulty, api_key
                    )
                    st.session_state.quiz_feedback = None

        if st.session_state.quiz_item:
            q_data = st.session_state.quiz_item
            st.info(f"**Question:** {q_data['question']}")

            student_ans = st.text_area(
                "Apna jawab yahan likhein:",
                height=130,
                placeholder="Exam style mein apna jawab likhein...",
            )

            if st.button("Evaluate My Answer"):
                if not student_ans.strip():
                    st.warning("Pehle apna jawab likhein.")
                else:
                    with st.spinner("Jawab check ho raha hai..."):
                        st.session_state.quiz_feedback = grade_viva_answer(
                            question=q_data["question"],
                            user_answer=student_ans,
                            reference_context=q_data["reference_context"],
                            source_label=q_data["source"],
                            api_key=api_key,
                        )

            if st.session_state.quiz_feedback:
                st.markdown("---")
                st.markdown(st.session_state.quiz_feedback)
                st.caption(f"Reference Source: **{q_data['source']}**")

    # ---------------- TAB 3: RAG EVALUATION BENCHMARK ----------------
    with tab_eval:
        st.subheader("Automated RAG Quality Benchmark (LLM-as-a-Judge)")
        st.markdown(
            "Uploaded PDFs se automatically synthetic test questions generate karke **Context Recall**, "
            "**Faithfulness**, aur **Answer Relevance** measure karein."
        )

        if st.button("Run RAG Benchmark (4 Test Queries)", type="primary"):
            progress_bar = st.progress(0.0, text="Initializing benchmark...")
            try:
                results = run_rag_evaluation(
                    st.session_state.rag_store,
                    api_key=api_key,
                    progress_callback=lambda p, msg: progress_bar.progress(p, text=msg),
                )
                st.session_state.eval_results = results
                progress_bar.empty()
            except Exception as e:
                progress_bar.empty()
                st.error(f"Evaluation failed: {e}")

        if st.session_state.eval_results:
            summary = st.session_state.eval_results["summary"]
            details = st.session_state.eval_results["details"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Context Recall", f"{summary['context_recall']}%", "Retrieval Accuracy")
            m2.metric("Faithfulness", f"{summary['faithfulness']}%", "Zero Hallucination")
            m3.metric("Answer Relevance", f"{summary['answer_relevance']}%", "Response Quality")

            st.divider()
            st.subheader("Per-Query Diagnostic Breakdown")
            df_eval = pd.DataFrame(
                [
                    {
                        "Question": d["question"],
                        "Source": d["expected_source"],
                        "Recall (%)": d["context_recall"],
                        "Faithfulness (%)": d["faithfulness"],
                        "Relevance (%)": d["answer_relevance"],
                    }
                    for d in details
                ]
            )
            st.dataframe(df_eval, use_container_width=True, hide_index=True)

            for idx, d in enumerate(details, start=1):
                with st.expander(f"Test Case {idx}: {d['question']}"):
                    st.markdown(f"**Ground Truth:** {d['ground_truth']}")
                    st.markdown(f"**RAG Generated Answer:** {d['generated_answer']}")