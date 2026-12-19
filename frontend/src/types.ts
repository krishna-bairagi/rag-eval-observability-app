export type RetrievalMode = "dense" | "bm25" | "rrf" | "dbsf";
export type ClaimStatus = "supported" | "partial" | "unsupported";
export type GuardrailRisk = "low" | "medium" | "high" | "critical";

export interface HealthResponse {
  status: string;
  service: string;
  corpus_count: number;
  categories: string[];
  benchmark_queries: number;
  retrieval_modes: RetrievalMode[];
}

export interface CorpusDocument {
  doc_id: string;
  title: string;
  category: string;
  source: string;
  tags: string[];
  content: string;
  is_custom: boolean;
}

export interface CorpusResponse {
  total_count: number;
  categories: string[];
  benchmark_query_count: number;
  documents: CorpusDocument[];
}

export interface CorpusUploadRequest {
  title: string;
  category: string;
  content: string;
  source?: string;
  tags?: string[];
}

export interface CorpusUploadResponse {
  document: CorpusDocument;
  total_count: number;
  categories: string[];
  reindex_ms: number;
}

export interface SearchRequest {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  alpha: number;
  rrf_k: number;
  category?: string | null;
}

export interface RetrievedChunk {
  doc_id: string;
  title: string;
  category: string;
  source: string;
  snippet: string;
  content: string;
  tags: string[];
  highlighted_terms: string[];
  dense_score: number;
  dense_rank: number;
  bm25_score: number;
  bm25_rank: number;
  rrf_score: number;
  dbsf_score: number;
  fused_score: number;
  final_rank: number;
  citation_tag: string;
}

export interface ModeComparisonItem {
  doc_id: string;
  title: string;
  category: string;
  score: number;
  rank: number;
}

export interface LatencyBreakdown {
  dense_ms: number;
  bm25_ms: number;
  fusion_ms: number;
  total_ms: number;
}

export interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  alpha: number;
  rrf_k: number;
  top_k: number;
  total_candidates: number;
  latency: LatencyBreakdown;
  results: RetrievedChunk[];
  comparisons: Record<RetrievalMode, ModeComparisonItem[]>;
  drafted_answer: string;
}

export interface EvidenceChunkInput {
  doc_id: string;
  title: string;
  content: string;
}

export interface PassAtKInput {
  n_samples: number;
  c_correct: number;
  k_values: number[];
}

export interface PassAtKResult {
  n_samples: number;
  c_correct: number;
  estimates: Record<string, number>;
}

export interface EvaluateRequest {
  query: string;
  answer: string;
  evidence: EvidenceChunkInput[];
  auto_retrieve_top_k?: number;
  pass_at_k?: PassAtKInput;
}

export interface SentenceAudit {
  index: number;
  sentence: string;
  support_score: number;
  status: ClaimStatus;
  cited_doc_ids: string[];
  best_supporting_doc_id: string | null;
  best_supporting_title: string | null;
  supporting_snippet: string | null;
  unsupported_numbers: string[];
  reason: string;
}

export interface GuardrailFinding {
  rule_id: string;
  category: "prompt_injection" | "pii";
  severity: GuardrailRisk;
  location: "query" | "answer";
  description: string;
  redacted_match: string;
  remediation: string;
}

export interface GuardrailReport {
  passed: boolean;
  risk_level: GuardrailRisk;
  injection_detected: boolean;
  pii_detected: boolean;
  findings: GuardrailFinding[];
}

export interface EvaluateResponse {
  query: string;
  faithfulness_score: number;
  citation_precision: number;
  citation_recall: number;
  context_utilization: number;
  hallucination_rate: number;
  verdict: "grounded" | "partially_grounded" | "ungrounded";
  used_evidence: EvidenceChunkInput[];
  sentence_audits: SentenceAudit[];
  unsupported_claims: string[];
  guardrails: GuardrailReport;
  pass_at_k: PassAtKResult | null;
  eval_latency_ms: number;
}

export interface ModeBenchmarkMetrics {
  mode: RetrievalMode;
  recall_at_3: number;
  recall_at_5: number;
  mrr: number;
  ndcg_at_5: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
}

export interface BenchmarkQueryOutcome {
  query_id: string;
  query: string;
  query_type: string;
  relevant_doc_ids: string[];
  top_hits_by_mode: Record<RetrievalMode, string[]>;
  ndcg_by_mode: Record<RetrievalMode, number>;
}

export interface BenchmarkResponse {
  query_count: number;
  corpus_size: number;
  alpha: number;
  rrf_k: number;
  best_mode_by_ndcg: RetrievalMode;
  best_mode_by_mrr: RetrievalMode;
  metrics: ModeBenchmarkMetrics[];
  per_query: BenchmarkQueryOutcome[];
  total_runtime_ms: number;
}
