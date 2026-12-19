"""Curated AI/ML & Systems Engineering Knowledge Base and Retrieval Benchmark Suite."""

from __future__ import annotations

from dataclasses import dataclass

from app.models import CorpusDocument


@dataclass(frozen=True)
class BenchmarkQuery:
    query_id: str
    query: str
    query_type: str
    relevance: dict[str, int]  # doc_id -> graded relevance (3=highly relevant, 2=relevant, 1=supporting)


INITIAL_CORPUS: list[CorpusDocument] = [
    CorpusDocument(
        doc_id="doc-grpo-01",
        title="GRPO vs PPO for Verifiable LLM Post-Training",
        category="LLM Post-Training",
        source="Post-Training Systems Runbook",
        tags=["grpo", "ppo", "rlvr", "kl-penalty", "post-training", "advantages"],
        content=(
            "Group Relative Policy Optimization (GRPO) eliminates the separate learned value-function "
            "critic required by PPO, cutting reinforcement learning GPU memory consumption by roughly 40%. "
            "For each prompt, GRPO samples a group of G completions (typically G=8 or G=16), scores every "
            "completion using deterministic verifiers or reward models, and computes group-normalized "
            "advantages A_i = (r_i - mean(r)) / (std(r) + 1e-6). A clipped surrogate objective with "
            "epsilon=0.2 constrains policy updates while an explicit reverse KL divergence penalty "
            "(beta=0.04) anchors the policy to the supervised fine-tuned reference model to prevent "
            "reward hacking and formatting collapse."
        ),
    ),
    CorpusDocument(
        doc_id="doc-dpo-02",
        title="Direct Preference Optimization (DPO) & Offline Alignment",
        category="LLM Post-Training",
        source="Alignment Engineering Notes",
        tags=["dpo", "rlhf", "preference-pairs", "beta", "offline-alignment"],
        content=(
            "Direct Preference Optimization (DPO) reformulates the RLHF objective into a closed-form "
            "binary cross-entropy loss over chosen and rejected response pairs (y_w, y_l), removing the "
            "need for an explicit reward model and online rollouts. The temperature parameter beta "
            "(commonly 0.1 to 0.5) controls deviation from the reference policy pi_ref. In practice, DPO "
            "converges faster than online RL for stylistic alignment and helpfulness, but degrades when "
            "preference pairs are off-policy or noisy; iterative DPO and length-normalized variants "
            "mitigate verbosity bias where the model inflates response length to increase implicit reward."
        ),
    ),
    CorpusDocument(
        doc_id="doc-lora-03",
        title="LoRA & QLoRA Fine-Tuning Hyperparameters in Production",
        category="LLM Post-Training",
        source="Fine-Tuning Playbook",
        tags=["lora", "qlora", "nf4", "adapters", "rank", "fine-tuning"],
        content=(
            "Low-Rank Adaptation (LoRA) injects trainable rank-decomposition matrices A and B into "
            "transformer linear projections (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj). "
            "Targeting all linear layers rather than attention-only projections consistently improves "
            "reasoning accuracy with rank r=16 or r=32 and scaling alpha=2*r. QLoRA quantizes the frozen "
            "base weights to 4-bit NormalFloat (NF4) with double quantization and paged AdamW optimizers, "
            "enabling 7B to 14B parameter adaptation on a single 24GB GPU while retaining over 98% of "
            "full-precision task quality."
        ),
    ),
    CorpusDocument(
        doc_id="doc-qdrant-04",
        title="Qdrant Hybrid Retrieval: Dense Embeddings + BM25/SPLADE Fusion",
        category="Hybrid Retrieval",
        source="Vector Search Architecture Guide",
        tags=["qdrant", "hybrid-search", "rrf", "dbsf", "bm25", "splade"],
        content=(
            "Qdrant hybrid search executes parallel prefetch queries across a dense semantic vector space "
            "and a lexical sparse vector space (BM25 or SPLADE) inside a single collection using named "
            "vectors. Reciprocal Rank Fusion (RRF) merges candidate rankings via 1 / (k + rank) with "
            "k=60, offering parameter-free robustness when raw score scales diverge. Distribution-Based "
            "Score Fusion (DBSF) normalizes each modality's scores using mean +/- 3 standard deviations "
            "into [0, 1] before weighted summation, preserving confidence gaps when one retriever finds "
            "an exact technical SKU, error code, or acronym match."
        ),
    ),
    CorpusDocument(
        doc_id="doc-hnsw-05",
        title="HNSW Indexing, Scalar Quantization & Payload Filtering",
        category="Hybrid Retrieval",
        source="Vector Database Tuning Manual",
        tags=["hnsw", "scalar-quantization", "int8", "payload-index", "recall"],
        content=(
            "Hierarchical Navigable Small World (HNSW) graphs balance search recall and latency through "
            "m (graph connectivity, typically 16-32), ef_construct (build breadth, 128-200), and query-time "
            "ef_search. Applying int8 scalar quantization compresses float32 embeddings by 4x and keeps "
            "hot vectors resident in RAM while optional oversampling (2x) plus float32 rescoring recovers "
            "99%+ Recall@10. Pre-filtering via inverted payload indexes on tenant_id and category avoids "
            "post-filter starvation where top-k candidates are discarded after graph traversal."
        ),
    ),
    CorpusDocument(
        doc_id="doc-chunking-06",
        title="Contextual Chunking & Citation Grounding for Enterprise RAG",
        category="Hybrid Retrieval",
        source="RAG Design Patterns",
        tags=["chunking", "contextual-retrieval", "citations", "rag", "overlap"],
        content=(
            "Naive fixed-size 512-token chunks frequently sever section headings, entity definitions, and "
            "numerical qualifiers from their surrounding clauses. Structure-aware recursive chunking "
            "(300-450 tokens with 15% overlap) paired with contextual chunk headers—prepending document "
            "title, section path, and canonical entity names before indexing—reduces retrieval failure "
            "rates by up to 35%. Attaching deterministic chunk_id anchors enables strict inline citations "
            "[doc-id] and automated sentence-level faithfulness verification downstream."
        ),
    ),
    CorpusDocument(
        doc_id="doc-livekit-07",
        title="LiveKit Real-Time Voice Agent Pipeline & <500ms Latency Budget",
        category="Voice AI Pipelines",
        source="Real-Time Audio Systems Spec",
        tags=["livekit", "webrtc", "vad", "stt", "tts", "voice-latency"],
        content=(
            "Production LiveKit voice agents stream bidirectional Opus audio over WebRTC rooms to "
            "eliminate HTTP polling jitter. Achieving sub-500ms voice-to-voice P50 latency requires "
            "pipelined streaming across four stages: Silero VAD speech endpointing (60-90ms), streaming "
            "Deepgram Nova STT partial transcripts (110ms), time-to-first-token LLM streaming (180ms), "
            "and sentence-buffered neural TTS synthesis (120ms). Barge-in interruption handling monitors "
            "VAD energy during agent playback to cancel active TTS audio frames within 80ms."
        ),
    ),
    CorpusDocument(
        doc_id="doc-livekit-08",
        title="Semantic Turn-Taking & Noise Suppression in Voice Agents",
        category="Voice AI Pipelines",
        source="Conversational Audio Engineering",
        tags=["turn-taking", "endpointing", "barge-in", "aec", "livekit", "silero"],
        content=(
            "Fixed silence thresholds (such as 500ms) either interrupt thoughtful users mid-sentence or "
            "introduce awkward pauses on crisp yes/no replies. Combining acoustic Silero VAD with a "
            "lightweight end-of-utterance (EOU) semantic classifier dynamically shortens endpointing to "
            "250ms for complete questions and extends patience to 1100ms when the transcript ends with "
            "a conjunction or hesitation marker. Acoustic Echo Cancellation (AEC) and Krisp background "
            "noise suppression prevent speaker bleed from triggering false barge-ins."
        ),
    ),
    CorpusDocument(
        doc_id="doc-langgraph-09",
        title="LangGraph Multi-Agent Orchestration & Persistent Checkpointing",
        category="Agent Orchestration",
        source="Agentic Architecture Blueprint",
        tags=["langgraph", "multi-agent", "state-graph", "checkpointing", "supervisor"],
        content=(
            "LangGraph models multi-agent workflows as typed cyclic state graphs where nodes read and "
            "return incremental state reducers and conditional edges route execution dynamically. A "
            "supervisor router dispatches specialized worker nodes (retriever, SQL analyst, verifier, "
            "writer) while enforcing max-step budgets to prevent infinite critique loops. Durable "
            "PostgreSQL checkpointers persist graph state after every super-step, unlocking time-travel "
            "replay, fault-tolerant retries, and human-in-the-loop interrupts before irreversible tool calls."
        ),
    ),
    CorpusDocument(
        doc_id="doc-agents-10",
        title="Tool-Call Reliability, Schema Validation & Reflexion Loops",
        category="Agent Orchestration",
        source="Agent Reliability Handbook",
        tags=["tool-calling", "pydantic", "retries", "circuit-breaker", "reflexion"],
        content=(
            "Autonomous agents fail disproportionately on malformed tool arguments, stale IDs, and "
            "transient API timeouts. Wrapping every tool boundary in strict Pydantic v2 validation returns "
            "structured field-level error diagnostics back to the model for bounded self-correction "
            "(max 2 retries). Idempotency keys protect mutating APIs against duplicate execution, while "
            "circuit breakers degrade gracefully to read-only cached fallbacks when downstream latency "
            "exceeds SLA thresholds."
        ),
    ),
    CorpusDocument(
        doc_id="doc-onnx-11",
        title="ONNX Runtime & INT8 Post-Training Quantization Benchmarks",
        category="Model Optimization",
        source="Inference Optimization Lab",
        tags=["onnx", "int8", "ptq", "qat", "calibration", "quantization"],
        content=(
            "Exporting PyTorch encoders and small LLMs to ONNX Runtime with static INT8 Post-Training "
            "Quantization (PTQ) yields 2.4x to 3.6x CPU throughput gains and 68% lower memory footprint. "
            "Static PTQ computes activation scale and zero-point tensors using a representative calibration "
            "dataset (256-512 domain samples) via MinMax or Entropy/KL-divergence observers. When sensitive "
            "attention or LayerNorm layers lose >1% accuracy, selective mixed-precision fallback keeps "
            "those operators in FP16/FP32 or applies Quantization-Aware Training (QAT) for 1-2 epochs."
        ),
    ),
    CorpusDocument(
        doc_id="doc-vllm-12",
        title="LLM Inference Throughput: PagedAttention & Speculative Decoding",
        category="Model Optimization",
        source="GPU Serving Engineering",
        tags=["vllm", "paged-attention", "kv-cache", "speculative-decoding", "fp8"],
        content=(
            "vLLM PagedAttention partitions each request's KV cache into non-contiguous fixed-size memory "
            "blocks, eliminating external fragmentation and boosting concurrent batch size by up to 3x "
            "under continuous batching. Prefix caching reuses system-prompt and shared-document KV blocks "
            "across requests, slashing time-to-first-token (TTFT) by 60% in RAG workloads. Speculative "
            "decoding pairs a fast draft model with exact target-model verification in a single forward "
            "pass, delivering 1.7x to 2.2x decode speedup with mathematically lossless output distribution."
        ),
    ),
    CorpusDocument(
        doc_id="doc-kafka-13",
        title="Kafka Streaming Feature Stores & Online-Offline Parity",
        category="Streaming Data & ML",
        source="Real-Time ML Platform Docs",
        tags=["kafka", "flink", "redis", "feature-store", "point-in-time", "skew"],
        content=(
            "Real-time fraud and recommendation models ingest clickstream and transaction events via "
            "Apache Kafka topics partitioned by entity_id to preserve ordering. Apache Flink computes "
            "sliding event-time window aggregations (5m, 1h, 24h velocity counts) with watermark handling "
            "for late-arriving records, writing low-latency features into Redis (<5ms P99 lookup) and "
            "append-only Iceberg/Parquet tables for training. Point-in-time ASOF joins reconstruct exact "
            "historical feature states at label timestamps to eliminate training-serving skew and target leakage."
        ),
    ),
    CorpusDocument(
        doc_id="doc-drift-14",
        title="Streaming ML Observability, PSI Drift & Shadow Rollouts",
        category="Streaming Data & ML",
        source="MLOps Reliability Guide",
        tags=["drift", "psi", "observability", "shadow-deployment", "kafka", "slo"],
        content=(
            "Production ML pipelines track feature distribution drift continuously using Population "
            "Stability Index (PSI) and Kolmogorov-Smirnov tests over rolling Kafka prediction logs. "
            "PSI values above 0.20 trigger automated alerting and feature-freshness checks against "
            "upstream schema registries. Before promoting retrained models, shadow deployments mirror "
            "live production traffic asynchronously to compare prediction latency, calibration error, "
            "and business guardrails without impacting user-facing responses."
        ),
    ),
    CorpusDocument(
        doc_id="doc-eval-15",
        title="Deterministic RAG Evaluation, Faithfulness & Pass@k Verifiers",
        category="Eval & Guardrails",
        source="Evaluation Harness Spec",
        tags=["faithfulness", "groundedness", "ndcg", "mrr", "pass@k", "rag-eval"],
        content=(
            "Reliable RAG evaluation separates retrieval quality from generation faithfulness. Retrieval "
            "is benchmarked deterministically with Recall@k, Mean Reciprocal Rank (MRR), and graded "
            "NDCG@k over curated golden query sets. Generation groundedness verifies every claim and "
            "numerical statistic against retrieved evidence chunks to measure citation precision, "
            "citation recall, and hallucination rate. For stochastic coding and agent tasks, the unbiased "
            "pass@k estimator 1 - C(n - c, k) / C(n, k) measures single- and multi-attempt reliability "
            "without high-variance naive sampling bias."
        ),
    ),
    CorpusDocument(
        doc_id="doc-guard-16",
        title="Defense-in-Depth Guardrails: Prompt Injection & PII Redaction",
        category="Eval & Guardrails",
        source="AI Security Engineering",
        tags=["guardrails", "prompt-injection", "pii", "security", "redaction", "jailbreak"],
        content=(
            "Enterprise RAG and agent systems face indirect prompt injection embedded inside retrieved "
            "documents as well as direct instruction overrides attempting to exfiltrate system prompts "
            "or invoke unauthorized tools. Defense-in-depth combines deterministic regex and structural "
            "policy filters (catching delimiter spoofing, override phrases, API tokens, SSNs, emails, "
            "and credit card numbers) with strict separation between trusted system instructions and "
            "untrusted data payloads. Outputs are audited pre-delivery to block PII leakage and enforce "
            "evidence-grounded refusals when context is insufficient."
        ),
    ),
]


BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(
        query_id="bq-01",
        query="How does GRPO eliminate the PPO critic network and control reward hacking?",
        query_type="hybrid",
        relevance={"doc-grpo-01": 3, "doc-dpo-02": 1},
    ),
    BenchmarkQuery(
        query_id="bq-02",
        query="Compare Qdrant RRF and DBSF score normalization for sparse and dense fusion",
        query_type="exact+technical",
        relevance={"doc-qdrant-04": 3, "doc-hnsw-05": 1, "doc-chunking-06": 1},
    ),
    BenchmarkQuery(
        query_id="bq-03",
        query="Voice agent latency budget under 500ms with WebRTC VAD STT and barge-in",
        query_type="hybrid",
        relevance={"doc-livekit-07": 3, "doc-livekit-08": 2},
    ),
    BenchmarkQuery(
        query_id="bq-04",
        query="How to compress PyTorch models using INT8 PTQ calibration and QAT fallback in ONNX",
        query_type="exact+technical",
        relevance={"doc-onnx-11": 3, "doc-hnsw-05": 1},
    ),
    BenchmarkQuery(
        query_id="bq-05",
        query="Preventing training-serving skew and target leakage with Kafka Flink and point-in-time joins",
        query_type="hybrid",
        relevance={"doc-kafka-13": 3, "doc-drift-14": 2},
    ),
    BenchmarkQuery(
        query_id="bq-06",
        query="Stateful cyclic multi-agent workflows with PostgreSQL checkpoints and human interrupts",
        query_type="conceptual",
        relevance={"doc-langgraph-09": 3, "doc-agents-10": 2},
    ),
    BenchmarkQuery(
        query_id="bq-07",
        query="Measuring unbiased pass@k reliability, NDCG, and hallucination groundedness in RAG",
        query_type="hybrid",
        relevance={"doc-eval-15": 3, "doc-chunking-06": 1},
    ),
    BenchmarkQuery(
        query_id="bq-08",
        query="Stopping indirect prompt injection, system prompt exfiltration, and PII token leaks",
        query_type="conceptual",
        relevance={"doc-guard-16": 3, "doc-agents-10": 1},
    ),
    BenchmarkQuery(
        query_id="bq-09",
        query="Accelerating GPU LLM serving with KV cache memory blocks and draft verification",
        query_type="conceptual",
        relevance={"doc-vllm-12": 3, "doc-onnx-11": 1},
    ),
    BenchmarkQuery(
        query_id="bq-10",
        query="Offline preference alignment without a reward model using chosen rejected pairs and beta",
        query_type="conceptual",
        relevance={"doc-dpo-02": 3, "doc-grpo-01": 2, "doc-lora-03": 1},
    ),
]
