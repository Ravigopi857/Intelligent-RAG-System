# Intelligent RAG System (Company Knowledge Portal)

An enterprise-ready, permission-aware **Advanced RAG** web application built with **Streamlit**, **Groq**, **Google Gemini Embeddings**, **Qdrant Cloud**, **MongoDB Atlas**, and **Jina AI Reranker**.

It solves three core enterprise AI challenges: **hallucinations**, **cross-user data leaks**, and **poor keyword/synonym recall**.

---

## Key Features

- **6-Stage Retrieval Ladder:** Switch dynamically between `Baseline (Vector)`, `Hybrid Search`, `Self-Query Filtering`, `Query Decomposition`, `Hybrid + Reranker`, and `Full Pipeline (Everything)`.
- **Hybrid Search + Fusion:** Combines 3072-dim semantic vector search (Qdrant) with exact keyword search (BM25) using **Reciprocal Rank Fusion (RRF, K=60)**.
- **Query Understanding:** Supports decomposition, synonym-aware rewriting, multi-query expansion, HyDE, and metadata year/edition filtering.
- **Neural Reranking:** Scores top 20 candidates using **Jina Reranker v3.5** (`jina-reranker-v3.5`) down to the top 4 passages.
- **Grounded Citations & Strict Refusal:** Generates deterministic answers (`temperature=0.0`) with numbered citations `[1]`, `[2]` and refuses unanswerable queries (*"I don't know based on the documents."*).
- **Live Document Ingestion & Deletion:** Upload multiple `.pdf`/`.txt` files, auto-chunk (500 tokens / 100 overlap), embed, index, and query immediately without restarting; delete with confirmation and backend permission checks.
- **Role-Based Access Control (RBAC):** `Admin`, `User`, and `Viewer` roles enforced at the database and Qdrant filter layer before chunks reach the LLM.
- **Enterprise UI:** Collapsible sidebar, Light/Dark themes, print support, safe cache clear, live retrieval stage progress, and newest-first chat history.

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
|                   STREAMLIT UI (app.py, src/ui/*)                 |
|  Login/Signup | Knowledge Assistant | Knowledge Base | Admin/Eval |
+--------+--------------------+--------------------+----------------+
         |                    |                    |
         v                    v                    v
+----------------+   +------------------+   +--------------------+
| Auth & RBAC    |   | Ingestion Engine |   | RAG Pipeline       |
| (MongoDB Atlas |   | PyMuPDF + Gemma  |   | (src/pipeline.py)  |
|  + JWT/bcrypt) |   | Tokenizer (500t) |   |                    |
+--------+-------+   +--------+---------+   +---------+----------+
         |                    |                       |
         | Allowed doc_ids    | Embed (3072-dim)      | 1. Decompose / Rewrite /
         |                    v                       |    Multi-Query / HyDE (Groq)
         |           +------------------+             | 2. Vector (Qdrant) + BM25
         +---------->| Qdrant Cloud DB  |<------------+ 3. RRF Fusion (k=60)
                     | + In-Memory BM25 |             | 4. Jina Reranker v3.5
                     +------------------+             | 5. Groq LLM Answer + [1][2]
                                                      v
                                            Grounded Answer + Citations
```

### Dual-Database Design
- **Qdrant Cloud:** Stores 3072-dimensional embeddings, chunk text, and payload metadata (`doc_id`, `chunk_id`, `year`, `latest`, `page`) for cosine search and RBAC filtering.
- **MongoDB Atlas:** Stores `users` (bcrypt hashes), `document_metadata` (ownership & `shared`/`private` visibility), `chat_history`, and `audit_logs` with connection pooling and retry recovery.

---

## Tech Stack

| Component | Technology |
|---|---|
| **UI** | Streamlit, Altair, Custom CSS (Light/Dark) |
| **LLM Inference** | Groq (`langchain-groq`, default `openai/gpt-oss-20b`, `temperature=0.0`) |
| **Embeddings** | Google Gemini (`models/gemini-embedding-001`, 3072 dims) |
| **Vector Store** | Qdrant Cloud (`qdrant-client`) |
| **Keyword Search** | BM25 (`rank-bm25`) + Reciprocal Rank Fusion |
| **Reranker** | Jina AI REST API (`jina-reranker-v3.5`) |
| **Database & Auth** | MongoDB Atlas (`pymongo`), `PyJWT`, `bcrypt` |
| **Doc Parsing & Chunking** | PyMuPDF (`pymupdf`), `langchain-text-splitters`, local Gemma tokenizer |
| **Evaluation & Tracing** | `ranx`, `pandas`, LangSmith (`@traceable`) |

---

## Project Structure

```text
├── app.py                     # Main Streamlit app, auth pages, sidebar & top controls
├── run_ladder.py              # CLI benchmark runner across the 6 RAG configurations
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment variables
├── data/
│   ├── raw/                   # Base company PDF & TXT knowledge documents
│   └── processed/             # ingestion_manifest.json
├── evaluation/
│   └── golden_dataset.csv     # 40-question evaluation dataset
├── experiments/               # Benchmark outputs & per-query step traces
├── scripts/
│   └── ingest.py              # Batch ingestion script for data/raw/
├── src/
│   ├── config.py              # Constants, 6-config LADDER, model & DB settings
│   ├── document_loader.py     # PDF, TXT, JSONL loaders & metadata extraction
│   ├── chunker.py             # 500-token / 100-overlap token-aware splitter
│   ├── vector_store.py        # Gemini embeddings & Qdrant upsert/delete/verify
│   ├── search.py              # Vector, BM25, RRF, hybrid concurrency, Jina rerank, caches
│   ├── pipeline_steps.py      # Groq self-query, transformations & cited generation
│   ├── pipeline.py            # End-to-end RAG orchestrator & stage callbacks
│   ├── evaluator.py           # Ranx IR metrics, refusal accuracy & quality checks
│   ├── auth/                  # MongoDB pooling, bcrypt/JWT security, RBAC service
│   └── ui/                    # Chat, Document Management, Admin views & CSS themes
└── tests/                     # Pytest suites (auth, ingestion, pipeline, eval, upgrades)
```

---

## Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Ravigopi857/Intelligent-RAG-System.git
cd Intelligent-RAG-System
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set your credentials:
- **LLM & Embeddings:** `GROQ_API_KEY`, `GROQ_MODEL`, `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_DIM`
- **Vector & Reranker:** `QDRANT_URL`, `QDRANT_API_KEY`, `JINA_API_KEY`
- **MongoDB & Auth:** `MONGODB_URL`, `MONGODB_DB_NAME`, `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `JWT_EXPIRY_HOURS`
- **Admin Bootstrap:** `BOOTSTRAP_ADMIN_USERNAME`, `BOOTSTRAP_ADMIN_EMAIL`, `BOOTSTRAP_ADMIN_PASSWORD`
- **Tracing (Optional):** `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`

### 3. Ingest Base Documents (First-Time Setup)
```bash
python scripts/ingest.py
```

### 4. Run the Application
```bash
streamlit run app.py
```

---

## Role-Based Access Control (RBAC)

| Role | Search Strategies | Document Access | Upload | Delete | Admin & Audit |
|---|---|---|---|---|---|
| **Admin** | All 6 | All documents | Private / Shared | Any document | Full access |
| **User** | All 6 | Shared + own private | Private only | Own private only | No |
| **Viewer** | Baseline, Hybrid + Reranker | Shared only | No | No | No |

---

## Testing & Evaluation

Run unit and integration tests:
```bash
pytest tests/ -v
```

Run benchmark evaluation against `evaluation/golden_dataset.csv` (40 questions covering factual, keyword, paraphrase, multi-document, edition, and unanswerable queries):
```bash
# Quick 2-question smoke test
python run_ladder.py --config baseline --limit 2

# Full 6-configuration benchmark
python run_ladder.py --config all
```

---

## Performance Optimizations

- `@lru_cache(maxsize=512)` on query embeddings to avoid duplicate Gemini API calls.
- Cached permission-filtered `BM25Retriever` instances.
- Concurrent execution via `ThreadPoolExecutor` for hybrid search (Vector + BM25), `multi_query` + `hyde`, multi-variant queries, and decomposed sub-questions.
- Regex fast-path in `plan_year()` skipping LLM self-query calls when no year/edition is mentioned.

---

## Roadmap

- Migrate in-memory BM25 to **Qdrant Sparse Vectors** for large-scale horizontal scaling.
- Store uploaded source files in cloud object storage (e.g., S3) for multi-instance deployments.
- Wire LLM-as-a-judge **Ragas** evaluation (`ragas` is listed in `requirements.txt`) alongside `ranx`.
- Persist Groq token usage per chat turn and add OCR support for scanned PDFs.

