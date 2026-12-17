# AI Study Assistant — Production Hybrid RAG Engine

**Live Demo:** [https://ai-study-assistant-deqeumzt8qnechhf3cokfe.streamlit.app](https://ai-study-assistant-deqeumzt8qnechhf3cokfe.streamlit.app)

An end-to-end Retrieval-Augmented Generation (RAG) study and exam-preparation platform built with **Python, Streamlit, LangChain, NumPy, PyMuPDF, and Gemini 3.5 Flash-Lite**. Designed to parse dense academic PDFs (including scanned pages and mathematical equations), retrieve exact context with zero hallucination, and evaluate student readiness via an interactive Viva grader and automated RAG benchmark suite.

## System Architecture

    PDF Upload ──► SHA-256 Disk Cache Check (rag_cache/)
                       │ (Cache Miss)
                       ▼
         PyMuPDF Text Extraction + Gemini Vision OCR Fallback
                       │
                       ▼
         Recursive Chunking (1000 chars, 200 overlap) + Gemini Embeddings
                       │
                       ▼
    User Query ──► Conversational Query Rewriter (Chat History Aware)
                       │
                       ▼
         Stage-1 Hybrid Retrieval: Dense Cosine + Okapi BM25 (RRF Fusion, Top-8)
                       │
                       ▼
         Stage-2 LLM Precision Re-ranker (Top-4 High-Signal Chunks)
                       │
                       ▼
         Grounded Streaming Response + Exact [PDF — Page N] Citations

## Key Engineering Features

* **Two-Stage Hybrid Retrieval:** Combines dense semantic vector search (`gemini-embedding-001`) with sparse keyword scoring (`Okapi BM25`) via **Reciprocal Rank Fusion (RRF)**, followed by an LLM precision re-ranker to preserve exact subject codes, formulas, and conceptual context.
* **Multimodal PDF & Vision OCR Pipeline:** Extracts native text via `PyMuPDF` and automatically falls back to Gemini Vision OCR for scanned or diagram-heavy pages.
* **SHA-256 Persistent Index Caching:** Hashes uploaded document bytes to cache chunk metadata and compressed NumPy embedding matrices (`.npz`), cutting repeat load times to `< 0.1s` and eliminating redundant embedding API calls.
* **Conversational Query Rewriting & Streaming:** Resolves follow-up pronouns into standalone search queries and streams responses token-by-token with retrieval/re-ranking latency telemetry (`ms`).
* **Interactive Viva & Exam Grader:** Generates difficulty-calibrated exam questions from indexed notes and grades student answers out of 10 with missing-concept diagnostics.
* **Automated RAG Evaluation Suite (LLM-as-a-Judge):** Generates synthetic Q&A test pairs from uploaded documents and measures **Context Recall**, **Faithfulness**, and **Answer Relevance**.

## Evaluation Results (Live Benchmark)

Evaluated via the built-in **LLM-as-a-Judge** suite (`gemini-3.5-flash-lite`) with **2-Stage LLM Re-ranking** enabled across multi-PDF technical study notes (`Module 1` & `Module 2`, 4 synthetic test queries):

| Metric | Score |
| :--- | :--- |
| Context Recall | 100.0% |
| Faithfulness | 100.0% |
| Answer Relevance | 100.0% |

## Tech Stack

* **Frontend & UI:** Streamlit
* **LLM & Embeddings:** Google Gemini (`gemini-3.5-flash-lite`, `models/gemini-embedding-001`)
* **Retrieval & Vector Math:** Custom NumPy Vector Store + Okapi BM25 + RRF
* **Document Processing:** PyMuPDF (`pymupdf`)

## Local Setup

    git clone https://github.com/anilphaldolia-byte/ai-study-assistant.git
    cd ai-study-assistant
    python -m venv venv
    .\venv\Scripts\activate
    python -m pip install -r requirements.txt

Create a `.env` file in the root directory:

    GOOGLE_API_KEY=your_gemini_api_key_here

Run the application:

    python -m streamlit run app.py
