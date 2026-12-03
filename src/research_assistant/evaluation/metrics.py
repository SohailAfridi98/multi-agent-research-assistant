"""Evaluation metrics, ground-truth scoring, and statistical aggregation."""

import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import FinalReport, ResearchFindings, ResearchPlan

_WORD_RE = re.compile(r"[a-z0-9]+")
_NEGATION_TOKENS: frozenset[str] = frozenset(
    {"not", "no", "never", "cannot", "zero", "none", "neither", "nor"}
)
_CONTRACTION_NEG_RE = re.compile(r"\b[a-z]+n't\b")
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("faster", "slower"),
    ("fewer", "more"),
    ("higher", "lower"),
    ("always", "never"),
    ("always", "sometimes"),
    ("reduce", "increase"),
    ("reduces", "increases"),
    ("improve", "degrade"),
    ("improves", "degrades"),
    ("helps", "hurts"),
    ("vulnerable", "immune"),
    ("stateless", "stateful"),
)


class LabeledClaim(BaseModel):
    """Independent ground-truth claim used for verification precision and recall."""

    statement: str = Field(min_length=1)
    label: Literal["supported", "unsupported", "contradictory"]


class EvalSample(BaseModel):
    """A benchmark research question with expected topics and ground-truth labels."""

    id: str = ""
    category: str = "general"
    query: str = Field(min_length=1)
    expected_topics: list[str] = Field(default_factory=list)
    reference_findings: list[str] = Field(default_factory=list)
    expects_contradiction: bool = False
    labeled_claims: list[LabeledClaim] = Field(default_factory=list)


class RunMetrics(BaseModel):
    """Measured quality, verification, latency, token, and error metrics for one run."""

    config_name: str
    sample_id: str = ""
    category: str = "general"
    run_index: int = 1
    task_completed: bool
    citation_accuracy: float = Field(ge=0.0, le=1.0)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    factual_support: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    contradiction_detected: bool | None = None
    expects_contradiction: bool = False
    verification_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    verification_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_seconds: float = Field(ge=0.0)
    token_source: Literal["provider", "estimated"] = "estimated"
    provider_input_tokens: int | None = Field(default=None, ge=0)
    provider_output_tokens: int | None = Field(default=None, ge=0)
    provider_total_tokens: int | None = Field(default=None, ge=0)
    estimated_input_tokens: int = Field(default=0, ge=0)
    estimated_output_tokens: int = Field(default=0, ge=0)
    estimated_tokens: int = Field(default=0, ge=0)
    estimated_api_cost_usd: float = Field(default=0.0, ge=0.0)
    retries: int = Field(default=0, ge=0)
    llm_api_calls: int = Field(default=0, ge=0)
    search_api_calls: int = Field(default=0, ge=0)
    api_calls: int = Field(default=0, ge=0)
    retrieved_evidence_count: int = Field(default=0, ge=0)
    contradictions: list[str] = Field(default_factory=list)
    error: str | None = None


def load_benchmark_dataset(path: str | Path | None = None) -> list[EvalSample]:
    """Load the 30-question ground-truth benchmark dataset from JSON."""
    target = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parent / "benchmark_dataset.json"
    )
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [EvalSample.model_validate(item) for item in raw]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def estimate_workflow_tokens(
    query: str,
    plan: ResearchPlan | None,
    findings: ResearchFindings | None,
    verification: VerificationResult | None,
    report_text: str,
    config_name: str = "multi_agent_with_verification",
    loops: int = 1,
) -> tuple[int, int]:
    """Heuristic fallback (input_tokens, output_tokens) scaled by active agents and loops."""
    plan_text = plan.model_dump_json() if plan is not None else ""
    evidence_text = (
        " ".join(f"{e.title} {e.snippet}" for e in findings.evidence)
        if findings is not None
        else ""
    )
    claims_text = (
        " ".join(c.statement for c in findings.key_claims) if findings is not None else ""
    )
    ver_text = verification.model_dump_json() if verification is not None else ""

    if config_name == "single_agent":
        # Researcher + Writer only (no Planner, no Verifier)
        input_chars = len(query) * 2 + len(evidence_text) + len(claims_text)
        output_chars = len(claims_text) + len(report_text)
    elif config_name == "multi_agent_no_verification":
        # Planner + Researcher + Writer only (no Verifier)
        input_chars = len(query) * 3 + len(plan_text) + len(evidence_text) + len(claims_text)
        output_chars = len(plan_text) + len(claims_text) + len(report_text)
    else:
        # Planner + loops * (Researcher + Verifier) + Writer
        rounds = max(1, loops)
        input_chars = (
            len(query) * (2 + 2 * rounds)
            + len(plan_text) * (1 + rounds)
            + len(evidence_text) * (2 * rounds)
            + len(claims_text) * (1 + rounds)
            + len(ver_text)
        )
        output_chars = (
            len(plan_text)
            + len(claims_text) * rounds
            + len(ver_text) * rounds
            + len(report_text)
        )

    in_tok = max(1, input_chars // 4) if input_chars else 0
    out_tok = max(1, output_chars // 4) if output_chars else 0
    return in_tok, out_tok


def estimate_api_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_rate_per_1m: float = 0.0,
    output_rate_per_1m: float = 0.0,
) -> float:
    """Estimate USD cost from token counts and per-1M rates (0.0 on free tier)."""
    cost = (input_tokens / 1_000_000) * input_rate_per_1m + (
        output_tokens / 1_000_000
    ) * output_rate_per_1m
    return round(max(0.0, cost), 6)


def compute_citation_accuracy(
    report: FinalReport | None,
    findings: ResearchFindings | None,
) -> float:
    """Denominator: total report citations. Numerator: citations matching retrieved URLs."""
    if report is None or not report.citations or findings is None or not findings.evidence:
        return 0.0
    valid_urls = {item.url.strip().rstrip("/") for item in findings.evidence}
    matched = sum(1 for cit in report.citations if cit.url.strip().rstrip("/") in valid_urls)
    return round(matched / len(report.citations), 4)


def compute_evidence_coverage(
    expected_topics: list[str],
    findings: ResearchFindings | None,
) -> float:
    """Denominator: len(expected_topics). Numerator: topics found in retrieved evidence."""
    if not expected_topics:
        return 1.0
    if findings is None or not findings.evidence:
        return 0.0
    corpus = " ".join(f"{e.title} {e.snippet}".lower() for e in findings.evidence)
    covered = sum(1 for topic in expected_topics if topic.lower() in corpus)
    return round(covered / len(expected_topics), 4)


def compute_factual_support(verification: VerificationResult | None) -> float:
    """Denominator: total verified_claims. Numerator: claims marked supported=True."""
    if verification is None or not verification.verified_claims:
        return 0.0
    supported = sum(1 for claim in verification.verified_claims if claim.supported)
    return round(supported / len(verification.verified_claims), 4)


def compute_unsupported_claim_rate(verification: VerificationResult | None) -> float:
    """Fraction of unique claims marked unsupported without double-counting."""
    if verification is None:
        return 0.0
    verified_norm = {
        c.statement.strip().lower()
        for c in verification.verified_claims
        if c.statement.strip()
    }
    demoted = sum(1 for c in verification.verified_claims if not c.supported)
    extra_unsupported: set[str] = set()
    for stmt in verification.unsupported_claims:
        norm = stmt.strip().lower()
        if norm and norm not in verified_norm:
            extra_unsupported.add(norm)
    unsupported_count = demoted + len(extra_unsupported)
    total = len(verification.verified_claims) + len(extra_unsupported)
    if total == 0:
        return 0.0
    return round(min(1.0, unsupported_count / total), 4)


def _has_explicit_negation(text: str) -> bool:
    lowered = text.lower()
    if _CONTRACTION_NEG_RE.search(lowered):
        return True
    tokens = set(_WORD_RE.findall(lowered))
    return bool(tokens & _NEGATION_TOKENS)


def _has_polarity_conflict(left: str, right: str) -> bool:
    """Detect negation-parity flips or explicit antonym clashes between two claims."""
    if _has_explicit_negation(left) != _has_explicit_negation(right):
        return True
    tokens_l = set(_WORD_RE.findall(left.lower()))
    tokens_r = set(_WORD_RE.findall(right.lower()))
    for word_a, word_b in _ANTONYM_PAIRS:
        if (word_a in tokens_l and word_b in tokens_r and word_b not in tokens_l) or (
            word_b in tokens_l and word_a in tokens_r and word_a not in tokens_l
        ):
            return True
    return False


def _token_overlap(a: str, b: str) -> float:
    tokens_a = {w for w in _WORD_RE.findall(a.lower()) if len(w) > 2}
    tokens_b = {w for w in _WORD_RE.findall(b.lower()) if len(w) > 2}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _semantic_similarity_matrix(
    left: list[str],
    right: list[str],
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> np.ndarray:
    if embed_fn is None:
        from research_assistant.tools.retrieval import _default_embed_fn

        embed_fn = _default_embed_fn()
    vecs_l = np.asarray(embed_fn(left), dtype=np.float32)
    vecs_r = np.asarray(embed_fn(right), dtype=np.float32)
    norms_l = np.where(np.linalg.norm(vecs_l, axis=1, keepdims=True) == 0, 1.0,
                       np.linalg.norm(vecs_l, axis=1, keepdims=True))
    norms_r = np.where(np.linalg.norm(vecs_r, axis=1, keepdims=True) == 0, 1.0,
                       np.linalg.norm(vecs_r, axis=1, keepdims=True))
    return (vecs_l / norms_l) @ (vecs_r / norms_r).T


def compute_verification_precision_recall(
    labeled_claims: list[LabeledClaim],
    verification: VerificationResult | None,
    threshold: float | None = None,
    use_semantic: bool = False,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    polarity_margin: float = 0.08,
) -> tuple[float | None, float | None]:
    """Compare supported claims against independent ground-truth labeled_claims.

    Uses polarity-aware contrastive matching so dense bi-encoder embeddings do not
    penalize accurate claims as false positives when a negative ground-truth claim
    shares topic vocabulary with flipped polarity.
    """
    if not labeled_claims:
        return None, None
    supported_gt = [c.statement for c in labeled_claims if c.label == "supported"]
    negative_gt = [c.statement for c in labeled_claims if c.label != "supported"]

    predicted_supported = (
        [c.statement for c in verification.verified_claims if c.supported]
        if verification is not None
        else []
    )

    if not predicted_supported:
        return 0.0, 0.0

    cutoff = threshold if threshold is not None else (0.72 if use_semantic else 0.45)

    if use_semantic:
        gt_all = [*supported_gt, *negative_gt]
        sim = _semantic_similarity_matrix(gt_all, predicted_supported, embed_fn=embed_fn)
        n_pos = len(supported_gt)
        pos_sim = sim[:n_pos, :] if n_pos else np.empty((0, len(predicted_supported)))
        neg_sim = sim[n_pos:, :] if negative_gt else np.empty((0, len(predicted_supported)))

        tp = 0
        for i, pos_stmt in enumerate(supported_gt):
            matched = False
            for k, pred_stmt in enumerate(predicted_supported):
                score_pos = float(pos_sim[i, k])
                if score_pos < cutoff or _has_polarity_conflict(pos_stmt, pred_stmt):
                    continue
                if negative_gt:
                    best_neg = float(np.max(neg_sim[:, k]))
                    if score_pos < best_neg - 0.03:
                        continue
                matched = True
                break
            if matched:
                tp += 1

        fp = 0
        for j, neg_stmt in enumerate(negative_gt):
            matched = False
            for k, pred_stmt in enumerate(predicted_supported):
                score_neg = float(neg_sim[j, k])
                if score_neg < cutoff or _has_polarity_conflict(neg_stmt, pred_stmt):
                    continue
                if supported_gt:
                    best_pos = float(np.max(pos_sim[:, k]))
                    if score_neg < best_pos + polarity_margin:
                        continue
                matched = True
                break
            if matched:
                fp += 1
    else:
        tp = 0
        for gt in supported_gt:
            matched = False
            for pred in predicted_supported:
                score_pos = _token_overlap(gt, pred)
                if score_pos < cutoff or _has_polarity_conflict(gt, pred):
                    continue
                if negative_gt and score_pos < max(_token_overlap(n, pred) for n in negative_gt):
                    continue
                matched = True
                break
            if matched:
                tp += 1

        fp = 0
        for neg in negative_gt:
            matched = False
            for pred in predicted_supported:
                score_neg = _token_overlap(neg, pred)
                if score_neg < cutoff or _has_polarity_conflict(neg, pred):
                    continue
                if supported_gt and score_neg <= max(
                    _token_overlap(p, pred) for p in supported_gt
                ):
                    continue
                matched = True
                break
            if matched:
                fp += 1

    fn = len(supported_gt) - tp
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    return precision, recall


def compute_p95(values: list[float]) -> float:
    """Compute the 95th percentile using nearest-rank interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[idx], 4)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(mean_v, 4), round(std_v, 4)


def aggregate_run_metrics(runs: list[RunMetrics]) -> dict[str, dict[str, float | None]]:
    """Aggregate per-run metrics per config without mixing provider and estimated tokens."""
    grouped: dict[str, list[RunMetrics]] = {}
    for run in runs:
        grouped.setdefault(run.config_name, []).append(run)

    summary: dict[str, dict[str, float | None]] = {}
    for name, items in grouped.items():
        n = len(items)
        comp_mean, _ = _mean_std([float(r.task_completed) for r in items])
        cit_mean, cit_std = _mean_std([r.citation_accuracy for r in items])
        cov_mean, cov_std = _mean_std([r.evidence_coverage for r in items])
        lat_mean, lat_std = _mean_std([r.latency_seconds for r in items])
        cost_total = round(sum(r.estimated_api_cost_usd for r in items), 6)

        fac_vals = [r.factual_support for r in items if r.factual_support is not None]
        fac_mean, fac_std = _mean_std(fac_vals) if fac_vals else (None, None)

        unsup_vals = [
            r.unsupported_claim_rate for r in items if r.unsupported_claim_rate is not None
        ]
        unsup_mean = _mean_std(unsup_vals)[0] if unsup_vals else None

        conflict_items = [
            r for r in items if r.expects_contradiction and r.contradiction_detected is not None
        ]
        contradiction_rate: float | None = (
            round(
                sum(bool(r.contradiction_detected) for r in conflict_items) / len(conflict_items),
                4,
            )
            if conflict_items
            else None
        )

        prec_vals = [
            r.verification_precision for r in items if r.verification_precision is not None
        ]
        rec_vals = [r.verification_recall for r in items if r.verification_recall is not None]
        prec_mean = _mean_std(prec_vals)[0] if prec_vals else None
        rec_mean = _mean_std(rec_vals)[0] if rec_vals else None

        provider_toks = [
            float(r.provider_total_tokens)
            for r in items
            if r.token_source == "provider" and r.provider_total_tokens is not None
        ]
        estimated_toks = [
            float(r.estimated_tokens) for r in items if r.token_source == "estimated"
        ]
        prov_mean, prov_std = _mean_std(provider_toks) if provider_toks else (None, None)
        est_mean, est_std = _mean_std(estimated_toks) if estimated_toks else (None, None)
        ev_mean, _ = _mean_std([float(r.retrieved_evidence_count) for r in items])

        summary[name] = {
            "sample_size": float(n),
            "task_completion_rate": comp_mean,
            "citation_accuracy": cit_mean,
            "citation_accuracy_std": cit_std,
            "evidence_coverage": cov_mean,
            "evidence_coverage_std": cov_std,
            "factual_support": fac_mean,
            "factual_support_std": fac_std,
            "unsupported_claim_rate": unsup_mean,
            "contradiction_detection_rate": contradiction_rate,
            "verification_precision": prec_mean,
            "verification_recall": rec_mean,
            "avg_latency_seconds": lat_mean,
            "std_latency_seconds": lat_std,
            "p95_latency_seconds": compute_p95([r.latency_seconds for r in items]),
            "provider_token_runs": float(len(provider_toks)),
            "avg_provider_tokens": round(prov_mean, 2) if prov_mean is not None else None,
            "std_provider_tokens": round(prov_std, 2) if prov_std is not None else None,
            "estimated_token_runs": float(len(estimated_toks)),
            "avg_estimated_tokens": round(est_mean, 2) if est_mean is not None else None,
            "std_estimated_tokens": round(est_std, 2) if est_std is not None else None,
            "total_estimated_cost_usd": cost_total,
            "total_retries": float(sum(r.retries for r in items)),
            "total_api_errors": float(sum(1 for r in items if r.error is not None)),
            "total_llm_api_calls": float(sum(r.llm_api_calls for r in items)),
            "total_search_api_calls": float(sum(r.search_api_calls for r in items)),
            "total_api_calls": float(sum(r.api_calls for r in items)),
            "avg_retrieved_evidence_count": round(ev_mean, 2),
        }
    return summary
