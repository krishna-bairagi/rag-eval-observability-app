# Hybrid RAG & Agent Eval Studio

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://rag-eval-observability-app.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React + TypeScript](https://img.shields.io/badge/React%2018-TypeScript%20%2B%20Vite-3178C6?style=for-the-badge&logo=react&logoColor=white)](https://vitejs.dev)
[![Tests](https://img.shields.io/badge/Pytest-19%20Passing-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](#testing)

A full-stack AI retrieval and agent evaluation observability workbench for comparing **Dense Semantic Cosine**, **BM25 Lexical**, **Reciprocal Rank Fusion (RRF)**, and **Distribution-Based Score Fusion (DBSF)** side-by-side, auditing **sentence-level RAG faithfulness & citation groundedness**, estimating unbiased **agent `pass@k`**, and enforcing **prompt-injection & PII guardrails**.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript SPA<br/>(Search Lab · Faithfulness Judge · Benchmark)"]
    API["FastAPI Service<br/>(api/index.py + backend/app/main.py)"]
    KB["Curated AI/ML Corpus<br/>(16+ Docs + Live Ingestion)"]
    RET["Hybrid Retrieval Engine<br/>(BM25 · 256-dim Dense Cosine · RRF · DBSF)"]
    EVAL["Deterministic Eval Engine<br/>(Faithfulness · Citations · pass@k · NDCG@5)"]
    GUARD["Security Guardrails<br/>(Prompt Injection · Delimiter · PII Redaction)"]

    UI <-->|"JSON / REST"| API
    API --> RET
    API --> EVAL
    API --> GUARD
    RET <--> KB
    EVAL <--> RET
```

## Key Capabilities

- **Hybrid Search Lab (`POST /api/search`)**:
  - Pure-Python **BM25** (`k1=1.5`, `b=0.75`) + **256-dim deterministic semantic vector cosine similarity** (TF-IDF unigrams, bigrams, character trigrams, and domain-concept projections).
  - Real-time **RRF** (`alpha / (k + rank_dense) + (1 - alpha) / (k + rank_bm25)`) and **DBSF** (`clamp((s - (mu - 3*sigma)) / (6*sigma), 0, 1)`) rank fusion with configurable `alpha`, `rrf_k`, `top_k`, and category filtering.
  - Per-chunk dense/sparse/fused score breakdown bars, matched-term highlighting, inline citation tags, and sub-millisecond stage latency telemetry (`dense_ms`, `bm25_ms`, `fusion_ms`, `total_ms`).
- **RAG Faithfulness & Guardrail Judge (`POST /api/evaluate`)**:
  - Sentence-level claim verification computing **Faithfulness Score**, **Hallucination Rate**, **Citation Precision**, **Citation Recall**, and **Context Utilization**.
  - Strict numerical consistency auditing to flag fabricated percentages, latencies, and metrics absent from retrieved evidence.
  - Unbiased **Chen et al. `pass@k`** estimator: `1 - C(n - c, k) / C(n, k)`.
  - Deterministic **Prompt Injection & PII Guardrail Auditor** detecting system override attempts, prompt exfiltration, jailbreaks, chat-template delimiter spoofing, API tokens, SSNs, payment cards, emails, and phone numbers with automatic redaction.
- **Retrieval Benchmark & Live Corpus Manager (`POST /api/benchmark`, `POST /api/corpus/upload`)**:
  - Built-in **10-query graded relevance benchmark** comparing Dense, BM25, RRF, and DBSF on `Recall@3`, `Recall@5`, `MRR`, `NDCG@5`, `P50`, and `P95` latency.
  - Live document ingestion endpoint that validates and immediately re-indexes new technical notes into both BM25 and Dense vector spaces.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service liveness, corpus size, categories, and supported retrieval modes |
| `GET` | `/api/corpus` | Returns all indexed documents, categories, and benchmark query count |
| `POST` | `/api/search` | Executes Dense, BM25, RRF, and DBSF side-by-side with latency breakdown |
| `POST` | `/api/evaluate` | Audits RAG faithfulness, citations, guardrails, and optional `pass@k` |
| `POST` | `/api/benchmark` | Runs the 10-query retrieval benchmark across all 4 modes |
| `POST` | `/api/corpus/upload` | Ingests a custom document live and re-indexes BM25 + Dense vectors |

## Local Development

### Backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
PYTHONPATH=backend uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Testing

```bash
source .venv/bin/activate
pytest -v backend/tests/test_app.py
```

## Deployment (Vercel)

Deployed as a unified FastAPI + Vite SPA serverless app via `vercel.json` and `api/index.py` (which mounts the built `frontend/dist` bundle with `StaticFiles(..., html=True)`).
