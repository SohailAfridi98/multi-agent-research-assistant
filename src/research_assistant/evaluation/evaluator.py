"""Benchmark runner with full token accounting, error logging, and checkpoint/resume."""

import csv
import json
import time
from pathlib import Path
from typing import Any

from research_assistant.agents.planner import create_research_plan
from research_assistant.agents.researcher import SearchFn, run_research
from research_assistant.agents.writer import format_report_markdown, write_report
from research_assistant.evaluation.metrics import (
    EvalSample,
    RunMetrics,
    aggregate_run_metrics,
    compute_citation_accuracy,
    compute_evidence_coverage,
    compute_factual_support,
    compute_unsupported_claim_rate,
    compute_verification_precision_recall,
    estimate_api_cost_usd,
    estimate_workflow_tokens,
)
from research_assistant.graph.workflow import run_research_workflow
from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import ResearchPlan, ResearchTask

CONFIG_NAMES: tuple[str, ...] = (
    "single_agent",
    "multi_agent_no_verification",
    "multi_agent_with_verification",
)


def _error_run(
    config_name: str,
    sample: EvalSample,
    run_index: int,
    elapsed: float,
    error_msg: str,
) -> RunMetrics:
    return RunMetrics(
        config_name=config_name,
        sample_id=sample.id,
        category=sample.category,
        run_index=run_index,
        task_completed=False,
        citation_accuracy=0.0,
        evidence_coverage=0.0,
        factual_support=0.0,
        unsupported_claim_rate=0.0,
        contradiction_detected=False,
        expects_contradiction=sample.expects_contradiction,
        verification_precision=0.0 if sample.labeled_claims else None,
        verification_recall=0.0 if sample.labeled_claims else None,
        latency_seconds=round(elapsed, 4),
        estimated_tokens=0,
        error=error_msg,
    )


def _run_config_once(
    config_name: str,
    sample: EvalSample,
    search_fn: SearchFn,
    llm: Any | None,
    run_index: int = 1,
    input_rate_per_1m: float = 0.0,
    output_rate_per_1m: float = 0.0,
    use_semantic_matching: bool = False,
) -> RunMetrics:
    start = time.perf_counter()
    try:
        if config_name == "single_agent":
            plan = ResearchPlan(
                original_query=sample.query,
                subtasks=[
                    ResearchTask(
                        task_id="S1",
                        question=sample.query,
                        search_queries=[sample.query],
                    )
                ],
            )
            findings = run_research(plan, search_fn=search_fn, llm=llm)
            verification = VerificationResult(
                is_sufficient=bool(findings.evidence),
                confidence=0.5,
                verified_claims=findings.key_claims,
            )
            report = write_report(plan, findings, verification, llm=llm)
            retries = 0
            api_calls = 2
            error_msg = None
        elif config_name == "multi_agent_no_verification":
            plan = create_research_plan(sample.query, llm=llm)
            findings = run_research(plan, search_fn=search_fn, llm=llm)
            verification = VerificationResult(
                is_sufficient=bool(findings.evidence),
                confidence=0.6,
                verified_claims=findings.key_claims,
            )
            report = write_report(plan, findings, verification, llm=llm)
            retries = 0
            api_calls = 3
            error_msg = None
        elif config_name == "multi_agent_with_verification":
            state = run_research_workflow(
                query=sample.query,
                search_fn=search_fn,
                llm=llm,
                max_loops=2,
            )
            plan = state.get("plan")
            findings = state.get("findings")
            verification = state.get("verification")
            report = state.get("report")
            loops = int(state.get("loop_count", 1))
            retries = max(0, loops - 1)
            api_calls = 2 + (loops * 2)
            error_msg = state.get("error")
        else:
            raise ValueError(f"Unknown configuration: {config_name}")
    except Exception as exc:
        return _error_run(
            config_name,
            sample,
            run_index,
            time.perf_counter() - start,
            f"{type(exc).__name__}: {exc}",
        )

    elapsed = time.perf_counter() - start
    report_text = format_report_markdown(report) if report is not None else ""
    in_tok, out_tok = estimate_workflow_tokens(
        sample.query, plan, findings, verification, report_text
    )
    prec, rec = compute_verification_precision_recall(
        sample.labeled_claims, verification, use_semantic=use_semantic_matching
    )
    contradiction_hit = bool(verification is not None and len(verification.contradictions) > 0)

    return RunMetrics(
        config_name=config_name,
        sample_id=sample.id,
        category=sample.category,
        run_index=run_index,
        task_completed=bool(
            report is not None and bool(report.executive_summary) and error_msg is None
        ),
        citation_accuracy=compute_citation_accuracy(report, findings),
        evidence_coverage=compute_evidence_coverage(sample.expected_topics, findings),
        factual_support=compute_factual_support(verification),
        unsupported_claim_rate=compute_unsupported_claim_rate(verification),
        contradiction_detected=contradiction_hit,
        expects_contradiction=sample.expects_contradiction,
        verification_precision=prec,
        verification_recall=rec,
        latency_seconds=round(elapsed, 4),
        estimated_input_tokens=in_tok,
        estimated_output_tokens=out_tok,
        estimated_tokens=in_tok + out_tok,
        estimated_api_cost_usd=estimate_api_cost_usd(
            in_tok, out_tok, input_rate_per_1m, output_rate_per_1m
        ),
        retries=retries,
        api_calls=api_calls,
        error=error_msg,
    )


def load_checkpoint(checkpoint_path: str | Path) -> list[RunMetrics]:
    """Load previously completed RunMetrics from a JSONL checkpoint file."""
    path = Path(checkpoint_path)
    if not path.exists():
        return []
    runs: list[RunMetrics] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            runs.append(RunMetrics.model_validate_json(line))
    return runs


def append_checkpoint(checkpoint_path: str | Path, metric: RunMetrics) -> None:
    """Append a single completed RunMetrics record to a JSONL checkpoint file."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(metric.model_dump_json() + "\n")


def export_runs_csv(runs: list[RunMetrics], csv_path: str | Path) -> None:
    """Export all per-run benchmark records to CSV."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RunMetrics.model_fields.keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            writer.writerow(run.model_dump())


def run_checkpointed_benchmark(
    samples: list[EvalSample],
    search_fn: SearchFn,
    llm: Any | None = None,
    num_runs: int = 1,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    delay_seconds: float = 0.0,
    input_rate_per_1m: float = 0.0,
    output_rate_per_1m: float = 0.0,
    use_semantic_matching: bool = False,
) -> tuple[list[RunMetrics], dict[str, dict[str, float]]]:
    """Run all configs over samples x num_runs with optional checkpointing and resume."""
    if not samples:
        raise ValueError("Evaluation dataset must contain at least one sample.")
    if num_runs < 1:
        raise ValueError("num_runs must be at least 1.")

    existing_runs: list[RunMetrics] = []
    completed_keys: set[tuple[int, str, str]] = set()
    if checkpoint_path is not None and resume:
        existing_runs = load_checkpoint(checkpoint_path)
        completed_keys = {
            (r.run_index, r.sample_id, r.config_name) for r in existing_runs
        }
    elif checkpoint_path is not None and Path(checkpoint_path).exists():
        Path(checkpoint_path).unlink()

    all_runs: list[RunMetrics] = list(existing_runs)
    for run_idx in range(1, num_runs + 1):
        for idx, sample in enumerate(samples, start=1):
            sample_obj = sample if sample.id else sample.model_copy(update={"id": f"Q-{idx:02d}"})
            for config_name in CONFIG_NAMES:
                key = (run_idx, sample_obj.id, config_name)
                if key in completed_keys:
                    continue
                metric = _run_config_once(
                    config_name=config_name,
                    sample=sample_obj,
                    search_fn=search_fn,
                    llm=llm,
                    run_index=run_idx,
                    input_rate_per_1m=input_rate_per_1m,
                    output_rate_per_1m=output_rate_per_1m,
                    use_semantic_matching=use_semantic_matching,
                )
                all_runs.append(metric)
                if checkpoint_path is not None:
                    append_checkpoint(checkpoint_path, metric)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)

    return all_runs, aggregate_run_metrics(all_runs)


def evaluate_dataset(
    samples: list[EvalSample],
    search_fn: SearchFn,
    llm: Any | None = None,
) -> dict[str, dict[str, float]]:
    """Run all three configurations on samples and return aggregated metrics."""
    _, summary = run_checkpointed_benchmark(samples=samples, search_fn=search_fn, llm=llm)
    return summary


def save_summary_json(summary: dict[str, dict[str, float]], path: str | Path) -> None:
    """Write aggregated summary statistics to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
