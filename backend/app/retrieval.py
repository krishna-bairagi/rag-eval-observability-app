"""Pure-Python Hybrid Retrieval Engine: BM25, Dense Semantic Cosine, RRF, and DBSF."""

from __future__ import annotations

import hashlib
import math
import re
import statistics
import time
from collections import Counter
from typing import Iterable

from app.corpus import INITIAL_CORPUS
from app.models import (
    CorpusDocument,
    CorpusUploadRequest,
    LatencyBreakdown,
    ModeComparisonItem,
    RetrievalMode,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "over",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "using",
        "via",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "without",
    }
)

# Domain-aligned semantic concept clusters used exclusively by the dense semantic projector
# to capture conceptual similarity beyond exact lexical overlap.
SEMANTIC_CONCEPT_MAP: dict[str, tuple[str, ...]] = {
    "grpo": ("concept_post_training", "concept_rl_policy", "concept_verifiable_reward"),
    "ppo": ("concept_post_training", "concept_rl_policy", "concept_critic"),
    "critic": ("concept_rl_policy", "concept_post_training"),
    "reward": ("concept_rl_policy", "concept_verifiable_reward", "concept_alignment"),
    "dpo": ("concept_post_training", "concept_alignment", "concept_preferences"),
    "preference": ("concept_alignment", "concept_preferences"),
    "preferences": ("concept_alignment", "concept_preferences"),
    "alignment": ("concept_alignment", "concept_post_training"),
    "chosen": ("concept_preferences", "concept_alignment"),
    "rejected": ("concept_preferences", "concept_alignment"),
    "lora": ("concept_finetuning", "concept_adapters", "concept_compression"),
    "qlora": ("concept_finetuning", "concept_adapters", "concept_compression"),
    "nf4": ("concept_compression", "concept_finetuning"),
    "qdrant": ("concept_vector_search", "concept_hybrid_fusion"),
    "rrf": ("concept_hybrid_fusion", "concept_ranking"),
    "dbsf": ("concept_hybrid_fusion", "concept_ranking", "concept_score_norm"),
    "fusion": ("concept_hybrid_fusion", "concept_ranking"),
    "bm25": ("concept_sparse_retrieval", "concept_hybrid_fusion"),
    "splade": ("concept_sparse_retrieval", "concept_hybrid_fusion"),
    "hnsw": ("concept_vector_search", "concept_indexing"),
    "chunking": ("concept_rag_context", "concept_citations"),
    "citations": ("concept_citations", "concept_rag_eval"),
    "livekit": ("concept_voice_ai", "concept_realtime_audio"),
    "webrtc": ("concept_voice_ai", "concept_realtime_audio"),
    "voice": ("concept_voice_ai", "concept_realtime_audio"),
    "audio": ("concept_voice_ai", "concept_realtime_audio"),
    "vad": ("concept_voice_ai", "concept_endpointing"),
    "stt": ("concept_voice_ai", "concept_realtime_audio"),
    "tts": ("concept_voice_ai", "concept_realtime_audio"),
    "barge": ("concept_voice_ai", "concept_endpointing"),
    "endpointing": ("concept_voice_ai", "concept_endpointing"),
    "silence": ("concept_voice_ai", "concept_endpointing"),
    "langgraph": ("concept_agents", "concept_state_graph"),
    "workflow": ("concept_agents", "concept_state_graph"),
    "workflows": ("concept_agents", "concept_state_graph"),
    "checkpoint": ("concept_state_graph", "concept_agents"),
    "checkpoints": ("concept_state_graph", "concept_agents"),
    "checkpointing": ("concept_state_graph", "concept_agents"),
    "interrupts": ("concept_state_graph", "concept_agents"),
    "supervisor": ("concept_agents", "concept_state_graph"),
    "tool": ("concept_agents", "concept_reliability"),
    "tools": ("concept_agents", "concept_reliability"),
    "onnx": ("concept_compression", "concept_inference_opt"),
    "int8": ("concept_compression", "concept_inference_opt"),
    "quantization": ("concept_compression", "concept_inference_opt"),
    "compress": ("concept_compression", "concept_inference_opt"),
    "ptq": ("concept_compression", "concept_inference_opt"),
    "qat": ("concept_compression", "concept_inference_opt"),
    "calibration": ("concept_compression", "concept_inference_opt"),
    "vllm": ("concept_gpu_serving", "concept_inference_opt"),
    "pagedattention": ("concept_gpu_serving", "concept_inference_opt"),
    "kv": ("concept_gpu_serving", "concept_inference_opt"),
    "blocks": ("concept_gpu_serving", "concept_inference_opt"),
    "draft": ("concept_gpu_serving", "concept_speculative"),
    "speculative": ("concept_gpu_serving", "concept_speculative"),
    "gpu": ("concept_gpu_serving", "concept_inference_opt"),
    "kafka": ("concept_streaming_ml", "concept_feature_store"),
    "flink": ("concept_streaming_ml", "concept_feature_store"),
    "redis": ("concept_streaming_ml", "concept_feature_store"),
    "skew": ("concept_feature_store", "concept_streaming_ml"),
    "leakage": ("concept_feature_store", "concept_streaming_ml"),
    "drift": ("concept_mlops_obs", "concept_streaming_ml"),
    "psi": ("concept_mlops_obs", "concept_streaming_ml"),
    "shadow": ("concept_mlops_obs", "concept_streaming_ml"),
    "faithfulness": ("concept_rag_eval", "concept_citations"),
    "groundedness": ("concept_rag_eval", "concept_citations"),
    "hallucination": ("concept_rag_eval", "concept_citations"),
    "ndcg": ("concept_rag_eval", "concept_ranking"),
    "mrr": ("concept_rag_eval", "concept_ranking"),
    "pass@k": ("concept_rag_eval", "concept_verifiable_reward"),
    "injection": ("concept_security", "concept_guardrails"),
    "exfiltration": ("concept_security", "concept_guardrails"),
    "pii": ("concept_security", "concept_guardrails"),
    "guardrails": ("concept_security", "concept_guardrails"),
    "redaction": ("concept_security", "concept_guardrails"),
    "jailbreak": ("concept_security", "concept_guardrails"),
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[@._-][a-z0-9]+)*")


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize technical prose while preserving terms like pass@k, int8, bm25, and p95."""
    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
        # Also split hyphen/underscore compounds so "point-in-time" matches "point" and "time"
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if len(part) > 1 and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(part)
    return tokens


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    """Deterministic signed feature hashing (Murmur-style via blake2b)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest[:4], "little")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return val % dim, sign


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    inv = 1.0 / norm
    return [v * inv for v in vec]


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, dot))


def _dbsf_normalize(raw_scores: dict[str, float]) -> dict[str, float]:
    """Distribution-Based Score Fusion normalization: clamp((s - (mu - 3*sigma)) / (6*sigma), 0, 1)."""
    if not raw_scores:
        return {}
    values = list(raw_scores.values())
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    if std <= 1e-9:
        max_v = max(values)
        if max_v <= 1e-9:
            return {doc_id: 0.0 for doc_id in raw_scores}
        return {doc_id: min(1.0, max(0.0, score / max_v)) for doc_id, score in raw_scores.items()}

    low = mean - 3.0 * std
    span = 6.0 * std
    return {
        doc_id: min(1.0, max(0.0, (score - low) / span))
        for doc_id, score in raw_scores.items()
    }


def _extract_snippet(content: str, query_tokens: set[str], max_chars: int = 240) -> str:
    """Select the highest-overlap sentence window as a readable snippet."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content.strip()) if s.strip()]
    if not sentences:
        return content[:max_chars]

    best_idx = 0
    best_overlap = -1
    for idx, sent in enumerate(sentences):
        toks = set(tokenize(sent))
        overlap = len(toks & query_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx

    snippet = sentences[best_idx]
    if len(snippet) < max_chars - 60 and best_idx + 1 < len(sentences):
        candidate = f"{snippet} {sentences[best_idx + 1]}"
        if len(candidate) <= max_chars + 40:
            snippet = candidate
    return snippet if len(snippet) <= max_chars + 40 else snippet[:max_chars].rstrip() + "..."


class HybridRetrievalEngine:
    """In-memory hybrid retrieval engine with BM25, Dense Semantic Cosine, RRF, and DBSF."""

    def __init__(
        self,
        documents: Iterable[CorpusDocument] | None = None,
        *,
        vector_dim: int = 256,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.vector_dim = vector_dim
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.documents: list[CorpusDocument] = list(documents) if documents is not None else list(INITIAL_CORPUS)
        self._doc_by_id: dict[str, CorpusDocument] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self._dense_vectors: dict[str, list[float]] = {}
        self._custom_counter: int = 0
        self._rebuild_index()

    def _document_text(self, doc: CorpusDocument) -> str:
        tags_text = " ".join(doc.tags)
        return f"{doc.title}. {doc.category}. {tags_text}. {doc.content}"

    def _rebuild_index(self) -> float:
        t0 = time.perf_counter()
        self._doc_by_id = {doc.doc_id: doc for doc in self.documents}
        self._doc_tokens.clear()
        self._doc_tf.clear()

        df: Counter[str] = Counter()
        total_len = 0
        for doc in self.documents:
            # Give title and tags modest lexical emphasis in BM25
            weighted_text = f"{doc.title} {doc.title} {' '.join(doc.tags)} {doc.content}"
            tokens = tokenize(weighted_text)
            self._doc_tokens[doc.doc_id] = tokens
            tf = Counter(tokens)
            self._doc_tf[doc.doc_id] = tf
            total_len += len(tokens)
            for term in tf.keys():
                df[term] += 1

        n_docs = max(len(self.documents), 1)
        self._avgdl = max(total_len / n_docs, 1.0)
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        self._dense_vectors = {
            doc.doc_id: self._embed_text(self._document_text(doc))
            for doc in self.documents
        }
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def _embed_text(self, text: str) -> list[float]:
        """Project text into a deterministic 256-dim semantic vector using TF-IDF + n-grams + concept map."""
        vec = [0.0] * self.vector_dim
        tokens = tokenize(text)
        if not tokens:
            return vec

        tf = Counter(tokens)
        default_idf = math.log(1.0 + len(self.documents))

        # 1. Weighted unigrams + semantic concept projection
        for tok, count in tf.items():
            weight = (1.0 + math.log(count)) * self._idf.get(tok, default_idf)
            bucket, sign = _hash_bucket(f"u:{tok}", self.vector_dim)
            vec[bucket] += sign * weight

            # Character trigrams capture morphological stems (e.g. quantize/quantization)
            if len(tok) >= 4:
                char_weight = 0.28 * weight
                for idx in range(len(tok) - 2):
                    trigram = tok[idx : idx + 3]
                    c_bucket, c_sign = _hash_bucket(f"c:{trigram}", self.vector_dim)
                    vec[c_bucket] += c_sign * char_weight

            # Domain semantic concepts capture paraphrase alignment
            concepts = SEMANTIC_CONCEPT_MAP.get(tok)
            if concepts:
                concept_weight = 1.65 * (1.0 + math.log(count))
                for concept in concepts:
                    s_bucket, s_sign = _hash_bucket(f"s:{concept}", self.vector_dim)
                    vec[s_bucket] += s_sign * concept_weight

        # 2. Bigrams capture multi-word technical phrases ("point time", "prompt injection")
        for left, right in zip(tokens, tokens[1:]):
            b_bucket, b_sign = _hash_bucket(f"b:{left}_{right}", self.vector_dim)
            vec[b_bucket] += b_sign * 0.65

        return _l2_normalize(vec)

    def list_categories(self) -> list[str]:
        return sorted({doc.category for doc in self.documents})

    def get_document(self, doc_id: str) -> CorpusDocument | None:
        return self._doc_by_id.get(doc_id)

    def add_document(self, payload: CorpusUploadRequest) -> tuple[CorpusDocument, float]:
        self._custom_counter += 1
        slug = re.sub(r"[^a-z0-9]+", "-", payload.title.lower()).strip("-")[:18] or "note"
        doc_id = f"doc-custom-{self._custom_counter:02d}-{slug}"
        while doc_id in self._doc_by_id:
            self._custom_counter += 1
            doc_id = f"doc-custom-{self._custom_counter:02d}-{slug}"

        clean_tags = [t.strip().lower() for t in payload.tags if t.strip()]
        if not clean_tags:
            # Derive lightweight keywords from title
            clean_tags = list(dict.fromkeys(tokenize(payload.title)))[:5]

        doc = CorpusDocument(
            doc_id=doc_id,
            title=payload.title.strip(),
            category=payload.category.strip(),
            source=payload.source.strip() or "User Ingested",
            tags=clean_tags,
            content=payload.content.strip(),
            is_custom=True,
        )
        self.documents.append(doc)
        reindex_ms = self._rebuild_index()
        return doc, reindex_ms

    def _score_bm25(self, query_tokens: list[str], candidate_ids: list[str]) -> dict[str, float]:
        scores: dict[str, float] = {}
        query_counts = Counter(query_tokens)
        k1 = self.bm25_k1
        b = self.bm25_b
        avgdl = self._avgdl

        for doc_id in candidate_ids:
            tf_map = self._doc_tf[doc_id]
            dl = len(self._doc_tokens[doc_id])
            score = 0.0
            for term, q_freq in query_counts.items():
                freq = tf_map.get(term, 0)
                if freq <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9)) * (1.0 + 0.15 * (q_freq - 1))
            scores[doc_id] = score
        return scores

    def _score_dense(self, query: str, candidate_ids: list[str]) -> dict[str, float]:
        q_vec = self._embed_text(query)
        return {
            doc_id: _cosine(q_vec, self._dense_vectors[doc_id])
            for doc_id in candidate_ids
        }

    def _draft_grounded_answer(self, results: list[RetrievedChunk]) -> str:
        if not results:
            return "No supporting documents matched the query in the current knowledge base."
        top_chunks = results[:2]
        sentences: list[str] = []
        for chunk in top_chunks:
            first_sent = re.split(r"(?<=[.!?])\s+", chunk.snippet.strip())[0].strip()
            if first_sent and not first_sent.endswith((".", "!", "?")):
                first_sent += "."
            sentences.append(f"{first_sent} [{chunk.doc_id}]")
        return " ".join(sentences)

    def search(self, request: SearchRequest) -> SearchResponse:
        t_total_start = time.perf_counter()

        candidates = [
            doc
            for doc in self.documents
            if not request.category or doc.category.lower() == request.category.lower()
        ]
        candidate_ids = [doc.doc_id for doc in candidates]
        query_tokens = tokenize(request.query)
        query_token_set = set(query_tokens)

        t_dense_start = time.perf_counter()
        dense_scores = self._score_dense(request.query, candidate_ids)
        dense_ms = (time.perf_counter() - t_dense_start) * 1000.0

        t_bm25_start = time.perf_counter()
        bm25_scores = self._score_bm25(query_tokens, candidate_ids)
        bm25_ms = (time.perf_counter() - t_bm25_start) * 1000.0

        t_fusion_start = time.perf_counter()
        dense_order = sorted(candidate_ids, key=lambda d: (-dense_scores[d], d))
        bm25_order = sorted(candidate_ids, key=lambda d: (-bm25_scores[d], d))

        dense_ranks = {doc_id: idx + 1 for idx, doc_id in enumerate(dense_order)}
        bm25_ranks = {doc_id: idx + 1 for idx, doc_id in enumerate(bm25_order)}

        alpha = request.alpha
        rrf_k = request.rrf_k

        rrf_scores = {
            doc_id: alpha * (1.0 / (rrf_k + dense_ranks[doc_id]))
            + (1.0 - alpha) * (1.0 / (rrf_k + bm25_ranks[doc_id]))
            for doc_id in candidate_ids
        }

        dense_norm = _dbsf_normalize(dense_scores)
        bm25_norm = _dbsf_normalize(bm25_scores)
        dbsf_scores = {
            doc_id: alpha * dense_norm[doc_id] + (1.0 - alpha) * bm25_norm[doc_id]
            for doc_id in candidate_ids
        }

        score_tables: dict[RetrievalMode, dict[str, float]] = {
            "dense": dense_scores,
            "bm25": bm25_scores,
            "rrf": rrf_scores,
            "dbsf": dbsf_scores,
        }

        order_by_mode: dict[RetrievalMode, list[str]] = {
            mode: sorted(candidate_ids, key=lambda d, m=mode: (-score_tables[m][d], d))
            for mode in ("dense", "bm25", "rrf", "dbsf")
        }

        selected_order = order_by_mode[request.mode][: request.top_k]
        fusion_ms = (time.perf_counter() - t_fusion_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        results: list[RetrievedChunk] = []
        for idx, doc_id in enumerate(selected_order, start=1):
            doc = self._doc_by_id[doc_id]
            doc_tok_set = set(self._doc_tokens[doc_id])
            matched = sorted(query_token_set & doc_tok_set)[:8]
            snippet = _extract_snippet(doc.content, query_token_set)
            results.append(
                RetrievedChunk(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    category=doc.category,
                    source=doc.source,
                    snippet=snippet,
                    content=doc.content,
                    tags=doc.tags,
                    highlighted_terms=matched,
                    dense_score=round(dense_scores[doc_id], 4),
                    dense_rank=dense_ranks[doc_id],
                    bm25_score=round(bm25_scores[doc_id], 4),
                    bm25_rank=bm25_ranks[doc_id],
                    rrf_score=round(rrf_scores[doc_id], 5),
                    dbsf_score=round(dbsf_scores[doc_id], 4),
                    fused_score=round(score_tables[request.mode][doc_id], 5),
                    final_rank=idx,
                    citation_tag=f"[{doc.doc_id}]",
                )
            )

        comparisons: dict[RetrievalMode, list[ModeComparisonItem]] = {}
        for mode in ("dense", "bm25", "rrf", "dbsf"):
            comparisons[mode] = [
                ModeComparisonItem(
                    doc_id=doc_id,
                    title=self._doc_by_id[doc_id].title,
                    category=self._doc_by_id[doc_id].category,
                    score=round(score_tables[mode][doc_id], 5),
                    rank=rank,
                )
                for rank, doc_id in enumerate(order_by_mode[mode][: request.top_k], start=1)
            ]

        return SearchResponse(
            query=request.query,
            mode=request.mode,
            alpha=request.alpha,
            rrf_k=request.rrf_k,
            top_k=request.top_k,
            total_candidates=len(candidate_ids),
            latency=LatencyBreakdown(
                dense_ms=round(dense_ms, 3),
                bm25_ms=round(bm25_ms, 3),
                fusion_ms=round(fusion_ms, 3),
                total_ms=round(total_ms, 3),
            ),
            results=results,
            comparisons=comparisons,
            drafted_answer=self._draft_grounded_answer(results),
        )
