"""Benchmark runner comparing single-agent and multi-agent configurations."""

import time
from typing import Any

from research_assistant.agents.planner import create_research_plan
from research_assistant.agents.researcher import SearchFn, run_research
from research_assistant.agents.writer import format_report_markdown, write_report
from research_assistant.evaluation.metrics import (
    EvalSample,
    RunMetrics,
    compute_citation_accuracy,
    compute_evidence_coverage,
    compute_factual_support,
    estimate_tokens,
)
from research_assistant.graph.workflow import run_research_workflow
from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import ResearchFindings, ResearchPlan, ResearchTask


def _run_single_agent(query: str, search_fn: SearchFn, llm: Any | None) -> RunMetrics:
    start = time.perf_counter()
    plan = ResearchPlan(
        original_query=query,
        subtasks=[ResearchTask(task_id="S1", question=query, search_queries=[query])],
    )
    findings = run_research(plan, search_fn=search_fn, llm=llm)
    pseudo_verification = VerificationResult(
        is_sufficient=bool(findings.evidence),
        confidence=0.5,
        verified_claims=findings.key_claims,
    )
    report = write_report(plan, findings, pseudo_verification, llm=llm)
    elapsed = time.perf_counter() - start
    report_text = format_report_markdown(report)
    return RunMetrics(
        config_name="single_agent",
        task_completed=bool(report.executive_summary),
        citation_accuracy=compute_citation_accuracy(report, findings),
        evidence_coverage=1.0,
        factual_support=compute_factual_support(pseudo_verification),
        latency_seconds=round(elapsed, 4),
        estimated_tokens=estimate_tokens(report_text),
    )


def _run_multi_agent_no_verification(
    query: str,
    search_fn: SearchFn,
    llm: Any | None,
    expected_topics: list[str],
) -> RunMetrics:
    start = time.perf_counter()
    plan = create_research_plan(query, llm=llm)
    findings = run_research(plan, search_fn=search_fn, llm=llm)
    pseudo_verification = VerificationResult(
        is_sufficient=bool(findings.evidence),
        confidence=0.6,
        verified_claims=findings.key_claims,
    )
    report = write_report(plan, findings, pseudo_verification, llm=llm)
    elapsed = time.perf_counter() - start
    report_text = format_report_markdown(report)
    return RunMetrics(
        config_name="multi_agent_no_verification",
        task_completed=bool(report.executive_summary),
        citation_accuracy=compute_citation_accuracy(report, findings),
        evidence_coverage=compute_evidence_coverage(expected_topics, findings),
        factual_support=compute_factual_support(pseudo_verification),
        latency_seconds=round(elapsed, 4),
        estimated_tokens=estimate_tokens(report_text),
    )


def _run_multi_agent_with_verification(
    query: str,
    search_fn: SearchFn,
    llm: Any | None,
    expected_topics: list[str],
) -> RunMetrics:
    start = time.perf_counter()
    state = run_research_workflow(query=query, search_fn=search_fn, llm=llm, max_loops=2)
    elapsed = time.perf_counter() - start
    report = state.get("report")
    findings = state.get("findings")
    verification = state.get("verification")
    report_text = format_report_markdown(report) if report is not None else ""
    return RunMetrics(
        config_name="multi_agent_with_verification",
        task_completed=bool(report is not None and state.get("error") is None),
        citation_accuracy=compute_citation_accuracy(report, findings),
        evidence_coverage=compute_evidence_coverage(expected_topics, findings),
        factual_support=compute_factual_support(verification),
        latency_seconds=round(elapsed, 4),
        estimated_tokens=estimate_tokens(report_text),
    )


def evaluate_dataset(
    samples: list[EvalSample],
    search_fn: SearchFn,
    llm: Any | None = None,
) -> dict[str, dict[str, float]]:
    """Run all three configurations on samples and return mean metrics per configuration."""
    if not samples:
        raise ValueError("Evaluation dataset must contain at least one sample.")

    grouped: dict[str, list[RunMetrics]] = {
        "single_agent": [],
        "multi_agent_no_verification": [],
        "multi_agent_with_verification": [],
    }

    for sample in samples:
        m1 = _run_single_agent(sample.query, search_fn, llm)
        m1 = m1.model_copy(
            update={
                "evidence_coverage": compute_evidence_coverage(
                    sample.expected_topics,
                    ResearchFindings(evidence=search_fn(sample.query)),
                )
            }
        )
        grouped["single_agent"].append(m1)
        grouped["multi_agent_no_verification"].append(
            _run_multi_agent_no_verification(sample.query, search_fn, llm, sample.expected_topics)
        )
        grouped["multi_agent_with_verification"].append(
            _run_multi_agent_with_verification(
                sample.query, search_fn, llm, sample.expected_topics
            )
        )

    summary: dict[str, dict[str, float]] = {}
    for name, runs in grouped.items():
        n = len(runs)
        summary[name] = {
            "task_completion_rate": round(sum(r.task_completed for r in runs) / n, 4),
            "citation_accuracy": round(sum(r.citation_accuracy for r in runs) / n, 4),
            "evidence_coverage": round(sum(r.evidence_coverage for r in runs) / n, 4),
            "factual_support": round(sum(r.factual_support for r in runs) / n, 4),
            "avg_latency_seconds": round(sum(r.latency_seconds for r in runs) / n, 4),
            "avg_estimated_tokens": round(sum(r.estimated_tokens for r in runs) / n, 2),
        }
    return summary
