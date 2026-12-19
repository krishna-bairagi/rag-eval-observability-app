"""FastAPI entrypoint for Hybrid RAG & Agent Eval Studio."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.corpus import BENCHMARK_QUERIES
from app.evaluator import evaluate_rag_response, run_retrieval_benchmark
from app.models import (
    BenchmarkRequest,
    BenchmarkResponse,
    CorpusResponse,
    CorpusUploadRequest,
    CorpusUploadResponse,
    EvaluateRequest,
    EvaluateResponse,
    SearchRequest,
    SearchResponse,
)
from app.retrieval import HybridRetrievalEngine

app = FastAPI(
    title="Hybrid RAG & Agent Eval Studio",
    version="1.0.0",
    description=(
        "Full-stack RAG retrieval and agent evaluation observability studio featuring "
        "BM25, Dense Semantic Cosine, Reciprocal Rank Fusion (RRF), Distribution-Based "
        "Score Fusion (DBSF), sentence-level faithfulness verification, pass@k estimation, "
        "and prompt-injection/PII guardrails."
    ),
)

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080",
)
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retrieval_engine = HybridRetrievalEngine()


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Service liveness and retrieval index telemetry."""
    return {
        "status": "ok",
        "service": "rag-eval-observability-app",
        "corpus_count": len(retrieval_engine.documents),
        "categories": retrieval_engine.list_categories(),
        "benchmark_queries": len(BENCHMARK_QUERIES),
        "retrieval_modes": ["dense", "bm25", "rrf", "dbsf"],
    }


@app.get("/api/corpus", response_model=CorpusResponse)
def get_corpus() -> CorpusResponse:
    """Return all indexed documents and category metadata."""
    return CorpusResponse(
        total_count=len(retrieval_engine.documents),
        categories=retrieval_engine.list_categories(),
        benchmark_query_count=len(BENCHMARK_QUERIES),
        documents=retrieval_engine.documents,
    )


@app.post("/api/search", response_model=SearchResponse)
def search_corpus(payload: SearchRequest) -> SearchResponse:
    """Execute hybrid retrieval comparing Dense, BM25, RRF, and DBSF side-by-side."""
    return retrieval_engine.search(payload)


@app.post("/api/evaluate", response_model=EvaluateResponse)
def evaluate_answer(payload: EvaluateRequest) -> EvaluateResponse:
    """Run deterministic RAG faithfulness, citation accuracy, guardrail audit, and pass@k."""
    return evaluate_rag_response(payload, retrieval_engine)


@app.post("/api/benchmark", response_model=BenchmarkResponse)
def benchmark_retrieval(payload: BenchmarkRequest | None = None) -> BenchmarkResponse:
    """Run the 10-query retrieval benchmark across Dense, BM25, RRF, and DBSF."""
    req = payload or BenchmarkRequest()
    return run_retrieval_benchmark(retrieval_engine, req)


@app.post("/api/corpus/upload", response_model=CorpusUploadResponse)
def upload_document(payload: CorpusUploadRequest) -> CorpusUploadResponse:
    """Ingest a custom document into the live retrieval index."""
    doc, reindex_ms = retrieval_engine.add_document(payload)
    return CorpusUploadResponse(
        document=doc,
        total_count=len(retrieval_engine.documents),
        categories=retrieval_engine.list_categories(),
        reindex_ms=reindex_ms,
    )
