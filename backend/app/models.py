"""Pydantic v2 data schemas for Hybrid RAG & Agent Eval Studio."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "rrf", "dbsf"]
ClaimStatus = Literal["supported", "partial", "unsupported"]
GuardrailRisk = Literal["low", "medium", "high", "critical"]


class CorpusDocument(BaseModel):
    doc_id: str
    title: str
    category: str
    source: str
    tags: list[str] = Field(default_factory=list)
    content: str
    is_custom: bool = False


class CorpusResponse(BaseModel):
    total_count: int
    categories: list[str]
    benchmark_query_count: int
    documents: list[CorpusDocument]


class CorpusUploadRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=160)
    category: str = Field(..., min_length=2, max_length=60)
    content: str = Field(..., min_length=30, max_length=10000)
    source: str = Field(default="User Ingested", max_length=120)
    tags: list[str] = Field(default_factory=list)


class CorpusUploadResponse(BaseModel):
    document: CorpusDocument
    total_count: int
    categories: list[str]
    reindex_ms: float


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: RetrievalMode = "rrf"
    top_k: int = Field(default=5, ge=1, le=15)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    category: str | None = None


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    category: str
    source: str
    snippet: str
    content: str
    tags: list[str] = Field(default_factory=list)
    highlighted_terms: list[str] = Field(default_factory=list)
    dense_score: float
    dense_rank: int
    bm25_score: float
    bm25_rank: int
    rrf_score: float
    dbsf_score: float
    fused_score: float
    final_rank: int
    citation_tag: str


class ModeComparisonItem(BaseModel):
    doc_id: str
    title: str
    category: str
    score: float
    rank: int


class LatencyBreakdown(BaseModel):
    dense_ms: float
    bm25_ms: float
    fusion_ms: float
    total_ms: float


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    alpha: float
    rrf_k: int
    top_k: int
    total_candidates: int
    latency: LatencyBreakdown
    results: list[RetrievedChunk]
    comparisons: dict[RetrievalMode, list[ModeComparisonItem]]
    drafted_answer: str


class EvidenceChunkInput(BaseModel):
    doc_id: str
    title: str = ""
    content: str = Field(..., min_length=1)


class PassAtKInput(BaseModel):
    n_samples: int = Field(default=10, ge=1, le=1000)
    c_correct: int = Field(default=4, ge=0, le=1000)
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])


class PassAtKResult(BaseModel):
    n_samples: int
    c_correct: int
    estimates: dict[str, float]


class EvaluateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=6000)
    evidence: list[EvidenceChunkInput] = Field(default_factory=list)
    auto_retrieve_top_k: int = Field(default=4, ge=1, le=10)
    pass_at_k: PassAtKInput | None = None


class SentenceAudit(BaseModel):
    index: int
    sentence: str
    support_score: float
    status: ClaimStatus
    cited_doc_ids: list[str] = Field(default_factory=list)
    best_supporting_doc_id: str | None = None
    best_supporting_title: str | None = None
    supporting_snippet: str | None = None
    unsupported_numbers: list[str] = Field(default_factory=list)
    reason: str


class GuardrailFinding(BaseModel):
    rule_id: str
    category: Literal["prompt_injection", "pii"]
    severity: GuardrailRisk
    location: Literal["query", "answer"]
    description: str
    redacted_match: str
    remediation: str


class GuardrailReport(BaseModel):
    passed: bool
    risk_level: GuardrailRisk
    injection_detected: bool
    pii_detected: bool
    findings: list[GuardrailFinding] = Field(default_factory=list)


class EvaluateResponse(BaseModel):
    query: str
    faithfulness_score: float
    citation_precision: float
    citation_recall: float
    context_utilization: float
    hallucination_rate: float
    verdict: Literal["grounded", "partially_grounded", "ungrounded"]
    used_evidence: list[EvidenceChunkInput]
    sentence_audits: list[SentenceAudit]
    unsupported_claims: list[str]
    guardrails: GuardrailReport
    pass_at_k: PassAtKResult | None = None
    eval_latency_ms: float


class BenchmarkRequest(BaseModel):
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)


class ModeBenchmarkMetrics(BaseModel):
    mode: RetrievalMode
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    p50_latency_ms: float
    p95_latency_ms: float


class BenchmarkQueryOutcome(BaseModel):
    query_id: str
    query: str
    query_type: str
    relevant_doc_ids: list[str]
    top_hits_by_mode: dict[RetrievalMode, list[str]]
    ndcg_by_mode: dict[RetrievalMode, float]


class BenchmarkResponse(BaseModel):
    query_count: int
    corpus_size: int
    alpha: float
    rrf_k: int
    best_mode_by_ndcg: RetrievalMode
    best_mode_by_mrr: RetrievalMode
    metrics: list[ModeBenchmarkMetrics]
    per_query: list[BenchmarkQueryOutcome]
    total_runtime_ms: float
