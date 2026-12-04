"""Evaluation metrics, ground-truth scoring, and statistical aggregation."""

import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import FinalReport, ResearchFindings, ResearchPlan

VERIFICATION_ENABLED_CONFIGS: frozenset[str] = frozenset({"multi_agent_with_verification"})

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

    @model_validator(mode="before")
    @classmethod
    def _accept_citation_validity_alias(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "citation_accuracy" not in data
            and "citation_validity" in data
        ):
            updated = dict(data)
            updated["citation_accuracy"] = updated.pop("citation_validity")
            return updated
        return data

    @property
    def citation_validity(self) -> float:
        """URL-grounding validity alias for backward-compatible ``citation_accuracy``."""
        return self.citation_accuracy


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


def compute_citation_validity(
    report: FinalReport | None,
    findings: ResearchFindings | None,
) -> float:
    """Measure URL-grounding validity of report citations against retrieved evidence.

    Numerator: report citations whose normalized URL (stripped, trailing slash removed)
        matches a URL in ``findings.evidence``.
    Denominator: total citations in ``report.citations``.
    Returns ``0.0`` when either the report citations or retrieved evidence is empty.

    Limitation: verifies URL provenance (non-hallucinated retrieved URLs) only; it does
    not verify semantic entailment or whether the cited source supports the surrounding claim.
    """
    if report is None or not report.citations or findings is None or not findings.evidence:
        return 0.0
    valid_urls = {item.url.strip().rstrip("/") for item in findings.evidence}
    matched = sum(1 for cit in report.citations if cit.url.strip().rstrip("/") in valid_urls)
    return round(matched / len(report.citations), 4)


def compute_citation_accuracy(
    report: FinalReport | None,
    findings: ResearchFindings | None,
) -> float:
    """Backward-compatible alias for :func:`compute_citation_validity`."""
    return compute_citation_validity(report, findings)


def compute_evidence_coverage(
    expected_topics: list[str],
    findings: ResearchFindings | None,
) -> float:
    """Measure lexical coverage of expected topics in retrieved evidence.

    Numerator: expected topics appearing as case-insensitive substrings in concatenated
        retrieved evidence titles and snippets.
    Denominator: ``len(expected_topics)`` (returns ``1.0`` if empty, ``0.0`` if no evidence).

    Limitation: lexical substring match only; does not verify semantic depth, accuracy,
    or whether the final report actually synthesizes the topic.
    """
    if not expected_topics:
        return 1.0
    if findings is None or not findings.evidence:
        return 0.0
    corpus = " ".join(f"{e.title} {e.snippet}".lower() for e in findings.evidence)
    covered = sum(1 for topic in expected_topics if topic.lower() in corpus)
    return round(covered / len(expected_topics), 4)


def _normalize_claim_statement(statement: str) -> str:
    """Normalize claim text for case- and whitespace-insensitive deduplication."""
    return " ".join(statement.strip().lower().split())


def _build_claim_population(verification: VerificationResult | None) -> tuple[int, int, int]:
    """Return ``(supported_count, unsupported_count, total_unique_claims)``.

    Builds a single canonical, deduplicated claim population across
    ``verification.verified_claims`` and ``verification.unsupported_claims`` so that
    :func:`compute_factual_support` and :func:`compute_unsupported_claim_rate` always
    share the exact same denominator and never double-count duplicate claims.

    If a normalized claim appears multiple times or is listed in ``unsupported_claims``,
    any unsupported marker conservatively classifies that unique claim as unsupported.
    """
    if verification is None:
        return 0, 0, 0

    claim_support: dict[str, bool] = {}
    for claim in verification.verified_claims:
        norm = _normalize_claim_statement(claim.statement)
        if not norm:
            continue
        if norm not in claim_support:
            claim_support[norm] = bool(claim.supported)
        else:
            claim_support[norm] = claim_support[norm] and bool(claim.supported)

    for stmt in verification.unsupported_claims:
        norm = _normalize_claim_statement(stmt)
        if not norm:
            continue
        claim_support[norm] = False

    total = len(claim_support)
    supported = sum(1 for is_supported in claim_support.values() if is_supported)
    unsupported = total - supported
    return supported, unsupported, total


def compute_factual_support(verification: VerificationResult | None) -> float:
    """Compute supported fraction over the deduplicated verification claim population.

    Numerator: unique normalized claims marked ``supported=True`` (and not flagged in
        ``unsupported_claims``).
    Denominator: total unique normalized claims across ``verified_claims`` and
        ``unsupported_claims``.
    Returns ``0.0`` when ``verification`` is ``None`` or the claim population is empty.
    """
    supported, _, total = _build_claim_population(verification)
    if total == 0:
        return 0.0
    return round(supported / total, 4)


def compute_unsupported_claim_rate(verification: VerificationResult | None) -> float:
    """Compute unsupported fraction over the deduplicated verification claim population.

    Numerator: unique normalized claims marked ``supported=False`` in ``verified_claims``
        or listed in ``unsupported_claims`` (counted at most once).
    Denominator: total unique normalized claims across ``verified_claims`` and
        ``unsupported_claims`` (identical to :func:`compute_factual_support`).
    Returns ``0.0`` when ``verification`` is ``None`` or the claim population is empty.
    """
    _, unsupported, total = _build_claim_population(verification)
    if total == 0:
        return 0.0
    return round(unsupported / total, 4)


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


def _deduplicate_statements(statements: list[str]) -> list[str]:
    """Deduplicate statements by normalized text while preserving first-seen order."""
    seen: set[str] = set()
    unique: list[str] = []
    for stmt in statements:
        norm = _normalize_claim_statement(stmt)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(stmt)
    return unique


def _greedy_one_to_one_match(
    candidate_edges: list[tuple[float, bool, int, int]],
) -> tuple[int, int]:
    """Run greedy max-similarity 1-to-1 matching between predicted and ground-truth claims.

    Each tuple in ``candidate_edges`` is ``(score, is_positive_gt, gt_idx, pred_idx)``.
    Guarantees that:
    - Each unique predicted claim matches at most one ground-truth claim overall.
    - Each ground-truth claim matches at most one predicted claim.

    Returns ``(tp, fp)`` where ``tp`` is matched supported ground-truth claims and
    ``fp`` is matched negative (unsupported/contradictory) ground-truth claims.
    """
    ordered = sorted(
        candidate_edges,
        key=lambda edge: (-edge[0], 0 if edge[1] else 1, edge[2], edge[3]),
    )
    matched_preds: set[int] = set()
    matched_pos_gt: set[int] = set()
    matched_neg_gt: set[int] = set()

    for _, is_positive, gt_idx, pred_idx in ordered:
        if pred_idx in matched_preds:
            continue
        if is_positive:
            if gt_idx in matched_pos_gt:
                continue
            matched_pos_gt.add(gt_idx)
            matched_preds.add(pred_idx)
        else:
            if gt_idx in matched_neg_gt:
                continue
            matched_neg_gt.add(gt_idx)
            matched_preds.add(pred_idx)

    return len(matched_pos_gt), len(matched_neg_gt)


def compute_verification_precision_recall(
    labeled_claims: list[LabeledClaim],
    verification: VerificationResult | None,
    threshold: float | None = None,
    use_semantic: bool = False,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    polarity_margin: float = 0.08,
) -> tuple[float | None, float | None]:
    """Compare supported claims against independent ground-truth ``labeled_claims``.

    Uses polarity-aware contrastive matching combined with greedy max-similarity
    one-to-one bipartite matching (after deduplicating predicted supported claims) so that:
    - Each unique predicted claim matches at most one ground-truth claim.
    - Each ground-truth claim matches at most one predicted claim.
    - Unsupported or contradictory claims marked ``supported=False`` are never counted
      as supported, while those mistakenly marked ``supported=True`` are penalized as FPs.
    """
    if not labeled_claims:
        return None, None
    supported_gt = [c.statement for c in labeled_claims if c.label == "supported"]
    negative_gt = [c.statement for c in labeled_claims if c.label != "supported"]

    raw_predicted_supported = (
        [c.statement for c in verification.verified_claims if c.supported]
        if verification is not None
        else []
    )
    predicted_supported = _deduplicate_statements(raw_predicted_supported)

    if not predicted_supported:
        return 0.0, 0.0

    cutoff = threshold if threshold is not None else (0.72 if use_semantic else 0.45)

    n_pos = len(supported_gt)
    n_neg = len(negative_gt)
    n_pred = len(predicted_supported)

    if use_semantic:
        gt_all = [*supported_gt, *negative_gt]
        sim = _semantic_similarity_matrix(gt_all, predicted_supported, embed_fn=embed_fn)
        pos_sim = sim[:n_pos, :] if n_pos else np.empty((0, n_pred), dtype=np.float32)
        neg_sim = sim[n_pos:, :] if n_neg else np.empty((0, n_pred), dtype=np.float32)
    else:
        pos_sim = (
            np.asarray(
                [[_token_overlap(gt, pred) for pred in predicted_supported] for gt in supported_gt],
                dtype=np.float32,
            )
            if n_pos
            else np.empty((0, n_pred), dtype=np.float32)
        )
        neg_sim = (
            np.asarray(
                [[_token_overlap(gt, pred) for pred in predicted_supported] for gt in negative_gt],
                dtype=np.float32,
            )
            if n_neg
            else np.empty((0, n_pred), dtype=np.float32)
        )

    candidate_edges: list[tuple[float, bool, int, int]] = []

    for i, pos_stmt in enumerate(supported_gt):
        for k, pred_stmt in enumerate(predicted_supported):
            score_pos = float(pos_sim[i, k])
            if score_pos < cutoff or _has_polarity_conflict(pos_stmt, pred_stmt):
                continue
            if n_neg:
                best_neg = float(np.max(neg_sim[:, k]))
                if use_semantic:
                    if score_pos < best_neg - 0.03:
                        continue
                elif score_pos < best_neg:
                    continue
            candidate_edges.append((score_pos, True, i, k))

    for j, neg_stmt in enumerate(negative_gt):
        for k, pred_stmt in enumerate(predicted_supported):
            score_neg = float(neg_sim[j, k])
            if score_neg < cutoff or _has_polarity_conflict(neg_stmt, pred_stmt):
                continue
            if n_pos:
                best_pos = float(np.max(pos_sim[:, k]))
                if use_semantic:
                    if score_neg < best_pos + polarity_margin:
                        continue
                elif score_neg <= best_pos:
                    continue
            candidate_edges.append((score_neg, False, j, k))

    tp, fp = _greedy_one_to_one_match(candidate_edges)
    fn = n_pos - tp
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    return precision, recall


def compute_contradiction_metrics(
    runs: list[RunMetrics],
    *,
    applicable_configs: set[str] | frozenset[str] | None = VERIFICATION_ENABLED_CONFIGS,
) -> dict[str, int | float | None]:
    """Compute binary contradiction classification metrics over positive and negative runs.

    Evaluates only records from ``applicable_configs`` (defaults to verification-enabled
    configurations; pass ``None`` to evaluate all provided records).

    Failed records (``error is not None`` or ``task_completed is False``) and records
    with missing predictions/labels (``contradiction_detected is None`` or
    ``expects_contradiction is None``) are excluded from the confusion matrix rather
    than counted as true negatives, and reported via ``excluded``.
    """
    tp = fp = tn = fn = excluded = 0

    for run in runs:
        if applicable_configs is not None and run.config_name not in applicable_configs:
            continue
        if (
            run.error is not None
            or not run.task_completed
            or run.contradiction_detected is None
            or run.expects_contradiction is None
        ):
            excluded += 1
            continue

        expected = bool(run.expects_contradiction)
        predicted = bool(run.contradiction_detected)
        if expected and predicted:
            tp += 1
        elif not expected and predicted:
            fp += 1
        elif not expected and not predicted:
            tn += 1
        else:
            fn += 1

    evaluated = tp + fp + tn + fn
    if evaluated == 0:
        return {
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "evaluated": 0,
            "excluded": excluded,
            "contradiction_precision": None,
            "contradiction_recall": None,
            "contradiction_f1": None,
            "contradiction_accuracy": None,
        }

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round((2 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) > 0 else 0.0
    accuracy = round((tp + tn) / evaluated, 4)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "evaluated": evaluated,
        "excluded": excluded,
        "contradiction_precision": precision,
        "contradiction_recall": recall,
        "contradiction_f1": f1,
        "contradiction_accuracy": accuracy,
    }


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

        if name in VERIFICATION_ENABLED_CONFIGS:
            cm = compute_contradiction_metrics(
                items, applicable_configs=VERIFICATION_ENABLED_CONFIGS
            )
            c_tp = float(cm["tp"]) if cm["tp"] is not None else 0.0
            c_fp = float(cm["fp"]) if cm["fp"] is not None else 0.0
            c_tn = float(cm["tn"]) if cm["tn"] is not None else 0.0
            c_fn = float(cm["fn"]) if cm["fn"] is not None else 0.0
            c_eval = float(cm["evaluated"]) if cm["evaluated"] is not None else 0.0
            c_excl = float(cm["excluded"]) if cm["excluded"] is not None else 0.0
            c_prec = (
                float(cm["contradiction_precision"])
                if cm["contradiction_precision"] is not None
                else None
            )
            c_rec = (
                float(cm["contradiction_recall"])
                if cm["contradiction_recall"] is not None
                else None
            )
            c_f1 = (
                float(cm["contradiction_f1"]) if cm["contradiction_f1"] is not None else None
            )
            c_acc = (
                float(cm["contradiction_accuracy"])
                if cm["contradiction_accuracy"] is not None
                else None
            )
            contradiction_rate: float | None = (
                round(c_tp / (c_tp + c_fn), 4) if (c_tp + c_fn) > 0 else None
            )
        else:
            c_tp = c_fp = c_tn = c_fn = c_eval = c_excl = None
            c_prec = c_rec = c_f1 = c_acc = contradiction_rate = None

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
            "citation_validity": cit_mean,
            "citation_validity_std": cit_std,
            "citation_accuracy": cit_mean,
            "citation_accuracy_std": cit_std,
            "evidence_coverage": cov_mean,
            "evidence_coverage_std": cov_std,
            "factual_support": fac_mean,
            "factual_support_std": fac_std,
            "unsupported_claim_rate": unsup_mean,
            "contradiction_tp": c_tp,
            "contradiction_fp": c_fp,
            "contradiction_tn": c_tn,
            "contradiction_fn": c_fn,
            "contradiction_evaluated": c_eval,
            "contradiction_excluded": c_excl,
            "contradiction_precision": c_prec,
            "contradiction_recall": c_rec,
            "contradiction_f1": c_f1,
            "contradiction_accuracy": c_acc,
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
