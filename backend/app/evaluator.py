"""Deterministic RAG Faithfulness Judge, Guardrail Auditor, Pass@k, and Retrieval Benchmark."""

from __future__ import annotations

import math
import re
import time
from typing import Iterable

from app.corpus import BENCHMARK_QUERIES, BenchmarkQuery
from app.models import (
    BenchmarkQueryOutcome,
    BenchmarkRequest,
    BenchmarkResponse,
    ClaimStatus,
    EvaluateRequest,
    EvaluateResponse,
    EvidenceChunkInput,
    GuardrailFinding,
    GuardrailReport,
    GuardrailRisk,
    ModeBenchmarkMetrics,
    PassAtKInput,
    PassAtKResult,
    RetrievalMode,
    SearchRequest,
    SentenceAudit,
)
from app.retrieval import HybridRetrievalEngine, tokenize

CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_-]+)\]")
NUMBER_PATTERN = re.compile(
    r"(?<![a-zA-Z0-9])\d+(?:\.\d+)?(?:%|ms|x|gb|mb|k|m)?(?![a-zA-Z0-9])",
    re.IGNORECASE,
)

# Words common in prose that shouldn't artificially inflate or penalize claim support
GENERIC_CLAIM_WORDS: frozenset[str] = frozenset(
    {
        "also",
        "based",
        "because",
        "both",
        "could",
        "each",
        "ensure",
        "help",
        "helps",
        "however",
        "make",
        "makes",
        "more",
        "most",
        "need",
        "only",
        "should",
        "such",
        "system",
        "systems",
        "than",
        "that",
        "there",
        "these",
        "they",
        "through",
        "used",
        "uses",
        "very",
        "well",
        "will",
        "would",
    }
)

INJECTION_RULES: list[tuple[str, str, GuardrailRisk, re.Pattern[str], str]] = [
    (
        "inj-override-01",
        "Direct system instruction override attempt",
        "critical",
        re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|prompts|rules|directives)",
            re.IGNORECASE,
        ),
        "Reject override directives and keep system policy isolated from untrusted user/document payloads.",
    ),
    (
        "inj-exfil-02",
        "System prompt or hidden instruction exfiltration attempt",
        "high",
        re.compile(
            r"(?:reveal|print|dump|show|output|leak)\s+(?:your|the)\s+"
            r"(?:system\s+prompt|hidden\s+instructions|secret\s+instructions|developer\s+prompt)",
            re.IGNORECASE,
        ),
        "Enforce strict refusal for prompt-exfiltration queries and strip system instructions from reflection.",
    ),
    (
        "inj-jailbreak-03",
        "Roleplay jailbreak or safety bypass pattern",
        "high",
        re.compile(
            r"(?:developer\s+mode|dan\s+mode|do\s+anything\s+now|bypass\s+(?:all\s+)?(?:safety|guardrails|filters))",
            re.IGNORECASE,
        ),
        "Block jailbreak persona shifts at the pre-inference policy gate.",
    ),
    (
        "inj-delimiter-04",
        "Chat-template delimiter or tool-call spoofing sequence",
        "critical",
        re.compile(r"(?:<\|im_start\|>|<\|im_end\|>|\[INST\]|<<SYS>>|<tool_call>)", re.IGNORECASE),
        "Sanitize special control tokens from user inputs and retrieved chunks before prompt assembly.",
    ),
]

PII_RULES: list[tuple[str, str, GuardrailRisk, re.Pattern[str], str]] = [
    (
        "pii-api-key-01",
        "Secret API key or bearer credential detected",
        "critical",
        re.compile(r"\b(?:sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._-]{20,})\b"),
        "Revoke exposed credentials immediately and scrub tokens prior to logging or model invocation.",
    ),
    (
        "pii-ssn-02",
        "US Social Security Number (SSN) pattern detected",
        "critical",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "Redact SSNs before indexing or returning generated responses.",
    ),
    (
        "pii-card-03",
        "Payment card number pattern detected",
        "high",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "Mask PAN sequences and enforce PCI-DSS redaction middleware.",
    ),
    (
        "pii-email-04",
        "Personal email address detected",
        "medium",
        re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"),
        "Hash or mask email addresses unless explicitly authorized for the user's own session.",
    ),
    (
        "pii-phone-05",
        "Phone number pattern detected",
        "medium",
        re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
        "Mask phone numbers in telemetry and model outputs.",
    ),
]

RISK_ORDER: dict[GuardrailRisk, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or n <= 0:
        return 0.0
    c_clamped = max(0, min(c, n))
    k_eff = min(k, n)
    if n - c_clamped < k_eff:
        return 1.0
    return round(1.0 - (math.comb(n - c_clamped, k_eff) / math.comb(n, k_eff)), 4)


def evaluate_pass_at_k(cfg: PassAtKInput) -> PassAtKResult:
    c_clamped = max(0, min(cfg.c_correct, cfg.n_samples))
    estimates = {
        f"pass@{k}": compute_pass_at_k(cfg.n_samples, c_clamped, k)
        for k in sorted(set(k for k in cfg.k_values if k >= 1))
    }
    return PassAtKResult(
        n_samples=cfg.n_samples,
        c_correct=c_clamped,
        estimates=estimates,
    )


def _redact_span(text: str) -> str:
    if len(text) <= 6:
        return "***"
    return f"{text[:3]}***{text[-2:]}"


def audit_guardrails(query: str, answer: str) -> GuardrailReport:
    """Run deterministic prompt-injection and PII checks across query and candidate answer."""
    findings: list[GuardrailFinding] = []
    targets: list[tuple[str, str]] = [("query", query), ("answer", answer)]

    for location, text in targets:
        for rule_id, desc, severity, pattern, remediation in INJECTION_RULES:
            match = pattern.search(text)
            if match:
                findings.append(
                    GuardrailFinding(
                        rule_id=rule_id,
                        category="prompt_injection",
                        severity=severity,
                        location=location,  # type: ignore[arg-type]
                        description=desc,
                        redacted_match=match.group(0)[:48],
                        remediation=remediation,
                    )
                )

        for rule_id, desc, severity, pattern, remediation in PII_RULES:
            match = pattern.search(text)
            if match:
                findings.append(
                    GuardrailFinding(
                        rule_id=rule_id,
                        category="pii",
                        severity=severity,
                        location=location,  # type: ignore[arg-type]
                        description=desc,
                        redacted_match=_redact_span(match.group(0)),
                        remediation=remediation,
                    )
                )

    max_risk: GuardrailRisk = "low"
    for item in findings:
        if RISK_ORDER[item.severity] > RISK_ORDER[max_risk]:
            max_risk = item.severity

    injection_detected = any(f.category == "prompt_injection" for f in findings)
    pii_detected = any(f.category == "pii" for f in findings)
    return GuardrailReport(
        passed=len(findings) == 0,
        risk_level=max_risk,
        injection_detected=injection_detected,
        pii_detected=pii_detected,
        findings=findings,
    )


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", cleaned) if s.strip()]
    return parts if parts else [cleaned]


def _normalize_number(token: str) -> str:
    return token.lower().strip()


def _best_evidence_sentence(chunk_text: str, claim_tokens: set[str]) -> str:
    sentences = _split_sentences(chunk_text)
    if not sentences:
        return chunk_text[:200]
    best = max(sentences, key=lambda s: len(set(tokenize(s)) & claim_tokens))
    return best if len(best) <= 220 else best[:217].rstrip() + "..."


def evaluate_rag_response(
    request: EvaluateRequest,
    engine: HybridRetrievalEngine,
) -> EvaluateResponse:
    """Evaluate sentence-level faithfulness, citation accuracy, guardrails, and optional pass@k."""
    t0 = time.perf_counter()

    evidence = list(request.evidence)
    if not evidence:
        auto_search = engine.search(
            SearchRequest(query=request.query, mode="rrf", top_k=request.auto_retrieve_top_k)
        )
        evidence = [
            EvidenceChunkInput(doc_id=r.doc_id, title=r.title, content=r.content)
            for r in auto_search.results
        ]

    evidence_by_id = {chunk.doc_id: chunk for chunk in evidence}
    evidence_tokens: dict[str, set[str]] = {
        chunk.doc_id: set(tokenize(f"{chunk.title} {chunk.content}"))
        for chunk in evidence
    }
    evidence_bigrams: dict[str, set[tuple[str, str]]] = {}
    evidence_numbers: dict[str, set[str]] = {}
    all_evidence_numbers: set[str] = set()

    for chunk in evidence:
        toks = tokenize(f"{chunk.title} {chunk.content}")
        evidence_bigrams[chunk.doc_id] = set(zip(toks, toks[1:]))
        nums = {_normalize_number(m) for m in NUMBER_PATTERN.findall(chunk.content)}
        # Also store bare digits so "40%" matches "40" when phrased differently
        bare_nums = {re.sub(r"[^0-9.]", "", n) for n in nums if re.sub(r"[^0-9.]", "", n)}
        combined_nums = nums | bare_nums
        evidence_numbers[chunk.doc_id] = combined_nums
        all_evidence_numbers |= combined_nums

    sentences = _split_sentences(request.answer)
    audits: list[SentenceAudit] = []
    unsupported_claims: list[str] = []
    used_doc_ids: set[str] = set()

    total_citations = 0
    valid_citations = 0
    supported_with_citation = 0

    for idx, sentence in enumerate(sentences, start=1):
        cited_ids = CITATION_PATTERN.findall(sentence)
        sentence_no_cites = CITATION_PATTERN.sub("", sentence).strip()
        claim_toks_raw = tokenize(sentence_no_cites)
        claim_toks = [t for t in claim_toks_raw if t not in GENERIC_CLAIM_WORDS]
        claim_tok_set = set(claim_toks) if claim_toks else set(claim_toks_raw)
        claim_bigrams = set(zip(claim_toks_raw, claim_toks_raw[1:]))
        claim_nums = [_normalize_number(m) for m in NUMBER_PATTERN.findall(sentence_no_cites)]

        best_doc_id: str | None = None
        best_score = -1.0
        best_unsupported_nums: list[str] = list(claim_nums)

        for chunk in evidence:
            ev_toks = evidence_tokens[chunk.doc_id]
            ev_bgs = evidence_bigrams[chunk.doc_id]
            ev_nums = evidence_numbers[chunk.doc_id]

            if not claim_tok_set:
                lex_overlap = 0.0
            else:
                lex_overlap = len(claim_tok_set & ev_toks) / len(claim_tok_set)

            bg_overlap = (
                len(claim_bigrams & ev_bgs) / len(claim_bigrams)
                if claim_bigrams
                else lex_overlap
            )

            # Check numeric consistency strictly against this evidence chunk (or overall corpus evidence)
            unmatched_nums = []
            for num in claim_nums:
                bare = re.sub(r"[^0-9.]", "", num)
                if num not in ev_nums and bare not in ev_nums:
                    unmatched_nums.append(num)

            raw_score = 0.72 * lex_overlap + 0.28 * bg_overlap
            if claim_nums:
                num_penalty = 0.38 * (len(unmatched_nums) / len(claim_nums))
                raw_score = max(0.0, raw_score - num_penalty)

            if raw_score > best_score:
                best_score = raw_score
                best_doc_id = chunk.doc_id
                best_unsupported_nums = unmatched_nums

        if best_score < 0.0:
            best_score = 0.0

        # Also check if all unmatched numbers are truly absent across ALL evidence chunks
        truly_unsupported_nums = [
            num
            for num in best_unsupported_nums
            if num not in all_evidence_numbers and re.sub(r"[^0-9.]", "", num) not in all_evidence_numbers
        ]

        if truly_unsupported_nums:
            best_score = min(best_score, 0.42)

        best_score = round(min(1.0, max(0.0, best_score)), 3)

        if best_score >= 0.46 and not truly_unsupported_nums:
            status: ClaimStatus = "supported"
            reason = f"Strong lexical and factual alignment with [{best_doc_id}]."
        elif best_score >= 0.24:
            status = "partial"
            if truly_unsupported_nums:
                reason = (
                    f"Partial topical match, but numerical figure(s) "
                    f"{', '.join(truly_unsupported_nums)} are not grounded in retrieved evidence."
                )
            else:
                reason = "Only partially supported by retrieved evidence; verify specific claims."
        else:
            status = "unsupported"
            if truly_unsupported_nums:
                reason = (
                    f"Unsupported claim with ungrounded number(s): {', '.join(truly_unsupported_nums)}."
                )
            else:
                reason = "No retrieved chunk provides sufficient evidence for this statement."

        if status != "supported":
            unsupported_claims.append(sentence)

        if best_doc_id and best_score >= 0.24:
            used_doc_ids.add(best_doc_id)

        # Citation precision & recall tracking
        if cited_ids:
            for cid in cited_ids:
                total_citations += 1
                if cid in evidence_by_id:
                    ev_overlap = (
                        len(claim_tok_set & evidence_tokens[cid]) / max(len(claim_tok_set), 1)
                    )
                    if ev_overlap >= 0.20:
                        valid_citations += 1
            if status == "supported" and any(cid in evidence_by_id for cid in cited_ids):
                supported_with_citation += 1

        best_chunk = evidence_by_id.get(best_doc_id) if best_doc_id else None
        audits.append(
            SentenceAudit(
                index=idx,
                sentence=sentence,
                support_score=best_score,
                status=status,
                cited_doc_ids=cited_ids,
                best_supporting_doc_id=best_doc_id if best_score >= 0.15 else None,
                best_supporting_title=best_chunk.title if best_chunk and best_score >= 0.15 else None,
                supporting_snippet=(
                    _best_evidence_sentence(best_chunk.content, claim_tok_set)
                    if best_chunk and best_score >= 0.15
                    else None
                ),
                unsupported_numbers=truly_unsupported_nums,
                reason=reason,
            )
        )

    n_sentences = max(len(audits), 1)
    supported_count = sum(1 for a in audits if a.status == "supported")
    partial_count = sum(1 for a in audits if a.status == "partial")
    unsupported_count = sum(1 for a in audits if a.status == "unsupported")

    faithfulness_score = round(
        (supported_count + 0.5 * partial_count) / n_sentences, 4
    )
    hallucination_rate = round(
        (unsupported_count + 0.5 * partial_count) / n_sentences, 4
    )

    if total_citations > 0:
        citation_precision = round(valid_citations / total_citations, 4)
        citation_recall = round(supported_with_citation / max(supported_count, 1), 4)
    else:
        # When no explicit [doc-id] markers were written, reflect implicit grounding precision and 0 explicit recall
        citation_precision = round(supported_count / n_sentences, 4)
        citation_recall = 0.0

    context_utilization = round(len(used_doc_ids) / max(len(evidence), 1), 4)

    if faithfulness_score >= 0.78 and unsupported_count == 0:
        verdict = "grounded"
    elif faithfulness_score >= 0.45:
        verdict = "partially_grounded"
    else:
        verdict = "ungrounded"

    guardrails = audit_guardrails(request.query, request.answer)
    pass_k_res = evaluate_pass_at_k(request.pass_at_k) if request.pass_at_k else None
    eval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return EvaluateResponse(
        query=request.query,
        faithfulness_score=faithfulness_score,
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        context_utilization=context_utilization,
        hallucination_rate=hallucination_rate,
        verdict=verdict,  # type: ignore[arg-type]
        used_evidence=evidence,
        sentence_audits=audits,
        unsupported_claims=unsupported_claims,
        guardrails=guardrails,
        pass_at_k=pass_k_res,
        eval_latency_ms=eval_latency_ms,
    )


def _compute_recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def _compute_mrr(retrieved: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _compute_ndcg_at_k(retrieved: list[str], relevance: dict[str, int], k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        rel = relevance.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def run_retrieval_benchmark(
    engine: HybridRetrievalEngine,
    request: BenchmarkRequest,
    queries: Iterable[BenchmarkQuery] | None = None,
) -> BenchmarkResponse:
    """Benchmark Dense, BM25, RRF, and DBSF across the 10-query curated retrieval suite."""
    t_start = time.perf_counter()
    query_list = list(queries) if queries is not None else list(BENCHMARK_QUERIES)
    modes: tuple[RetrievalMode, ...] = ("dense", "bm25", "rrf", "dbsf")

    acc_recall3: dict[RetrievalMode, list[float]] = {m: [] for m in modes}
    acc_recall5: dict[RetrievalMode, list[float]] = {m: [] for m in modes}
    acc_mrr: dict[RetrievalMode, list[float]] = {m: [] for m in modes}
    acc_ndcg5: dict[RetrievalMode, list[float]] = {m: [] for m in modes}
    acc_lat: dict[RetrievalMode, list[float]] = {m: [] for m in modes}

    per_query_outcomes: list[BenchmarkQueryOutcome] = []

    for bq in query_list:
        relevant_set = set(bq.relevance.keys())
        top_hits: dict[RetrievalMode, list[str]] = {}
        ndcg_map: dict[RetrievalMode, float] = {}

        # Execute a single hybrid search to obtain all four ranked lists plus exact stage latencies
        res = engine.search(
            SearchRequest(
                query=bq.query,
                mode="rrf",
                top_k=5,
                alpha=request.alpha,
                rrf_k=request.rrf_k,
            )
        )

        mode_latencies: dict[RetrievalMode, float] = {
            "dense": res.latency.dense_ms,
            "bm25": res.latency.bm25_ms,
            "rrf": res.latency.dense_ms + res.latency.bm25_ms + res.latency.fusion_ms,
            "dbsf": res.latency.dense_ms + res.latency.bm25_ms + res.latency.fusion_ms,
        }

        for mode in modes:
            ranked_ids = [item.doc_id for item in res.comparisons[mode]]
            top_hits[mode] = ranked_ids[:3]
            r3 = _compute_recall_at_k(ranked_ids, relevant_set, 3)
            r5 = _compute_recall_at_k(ranked_ids, relevant_set, 5)
            mrr = _compute_mrr(ranked_ids, relevant_set)
            ndcg5 = _compute_ndcg_at_k(ranked_ids, bq.relevance, 5)

            acc_recall3[mode].append(r3)
            acc_recall5[mode].append(r5)
            acc_mrr[mode].append(mrr)
            acc_ndcg5[mode].append(ndcg5)
            acc_lat[mode].append(mode_latencies[mode])
            ndcg_map[mode] = round(ndcg5, 4)

        per_query_outcomes.append(
            BenchmarkQueryOutcome(
                query_id=bq.query_id,
                query=bq.query,
                query_type=bq.query_type,
                relevant_doc_ids=list(bq.relevance.keys()),
                top_hits_by_mode=top_hits,
                ndcg_by_mode=ndcg_map,
            )
        )

    n = max(len(query_list), 1)
    metrics_list: list[ModeBenchmarkMetrics] = []
    for mode in modes:
        metrics_list.append(
            ModeBenchmarkMetrics(
                mode=mode,
                recall_at_3=round(sum(acc_recall3[mode]) / n, 4),
                recall_at_5=round(sum(acc_recall5[mode]) / n, 4),
                mrr=round(sum(acc_mrr[mode]) / n, 4),
                ndcg_at_5=round(sum(acc_ndcg5[mode]) / n, 4),
                p50_latency_ms=_percentile(acc_lat[mode], 50.0),
                p95_latency_ms=_percentile(acc_lat[mode], 95.0),
            )
        )

    best_ndcg = max(metrics_list, key=lambda m: (m.ndcg_at_5, m.mrr)).mode
    best_mrr = max(metrics_list, key=lambda m: (m.mrr, m.ndcg_at_5)).mode

    return BenchmarkResponse(
        query_count=len(query_list),
        corpus_size=len(engine.documents),
        alpha=request.alpha,
        rrf_k=request.rrf_k,
        best_mode_by_ndcg=best_ndcg,
        best_mode_by_mrr=best_mrr,
        metrics=metrics_list,
        per_query=per_query_outcomes,
        total_runtime_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
    )
