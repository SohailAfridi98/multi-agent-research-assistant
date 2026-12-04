"""Benchmark runner with full token accounting, error logging, and checkpoint/resume."""

import csv
import json
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler, get_usage_metadata_callback
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import Runnable
from langchain_core.tracers.context import register_configure_hook

from research_assistant.agents.planner import create_research_plan
from research_assistant.agents.researcher import SearchFn, run_research
from research_assistant.agents.writer import format_report_markdown, write_report
from research_assistant.evaluation.metrics import (
    EvalSample,
    RunMetrics,
    aggregate_run_metrics,
    compute_citation_validity,
    compute_evidence_coverage,
    compute_factual_support,
    compute_unsupported_claim_rate,
    compute_verification_precision_recall,
    estimate_api_cost_usd,
    estimate_workflow_tokens,
)
from research_assistant.graph.workflow import run_research_workflow
from research_assistant.schemas.evidence import SourceEvidence, VerificationResult
from research_assistant.schemas.research import ResearchPlan, ResearchTask

CONFIG_NAMES: tuple[str, ...] = (
    "single_agent",
    "multi_agent_no_verification",
    "multi_agent_with_verification",
)


class _LLMTelemetryCallback(BaseCallbackHandler):
    """Counts actual LangChain LLM calls and captures fallback usage_metadata."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.llm_calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0
        self.has_usage_metadata: bool = False

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        with self._lock:
            self.llm_calls += 1
            try:
                generation = response.generations[0][0]
            except IndexError:
                return
            if isinstance(generation, ChatGeneration) and isinstance(
                generation.message, AIMessage
            ):
                usage = generation.message.usage_metadata
                if usage:
                    in_tok = int(usage.get("input_tokens", 0) or 0)
                    out_tok = int(usage.get("output_tokens", 0) or 0)
                    tot_tok = int(usage.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
                    self.input_tokens += in_tok
                    self.output_tokens += out_tok
                    self.total_tokens += tot_tok
                    self.has_usage_metadata = True


_LLM_TELEMETRY_VAR: ContextVar[_LLMTelemetryCallback | None] = ContextVar(
    "research_assistant_llm_telemetry",
    default=None,
)
register_configure_hook(_LLM_TELEMETRY_VAR, inheritable=True)


@contextmanager
def _capture_llm_telemetry() -> Generator[tuple[Any, _LLMTelemetryCallback], None, None]:
    """Capture provider usage_metadata via LangChain plus exact LLM call counts."""
    telemetry_cb = _LLMTelemetryCallback()
    token = _LLM_TELEMETRY_VAR.set(telemetry_cb)
    try:
        with get_usage_metadata_callback() as usage_cb:
            yield usage_cb, telemetry_cb
    finally:
        _LLM_TELEMETRY_VAR.reset(token)


class _CountingStructuredProxy:
    """Wraps non-LangChain mock structured runnables to count .invoke() calls."""

    def __init__(self, inner: Any, counter: dict[str, int]) -> None:
        self._inner = inner
        self._counter = counter

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self._counter["calls"] += 1
        return self._inner.invoke(*args, **kwargs)


class _CountingLLMProxy:
    """Counts calls on non-LangChain fake LLMs used in offline tests."""

    def __init__(self, inner: Any, counter: dict[str, int]) -> None:
        self._inner = inner
        self._counter = counter

    def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
        structured = self._inner.with_structured_output(*args, **kwargs)
        return _CountingStructuredProxy(structured, self._counter)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _extract_provider_tokens(
    usage_cb: Any,
    telemetry_cb: _LLMTelemetryCallback,
) -> tuple[int, int, int] | None:
    """Return (input, output, total) provider tokens, or None if unavailable."""
    usage_map = getattr(usage_cb, "usage_metadata", None) or {}
    if usage_map:
        in_tok = sum(int(m.get("input_tokens", 0) or 0) for m in usage_map.values())
        out_tok = sum(int(m.get("output_tokens", 0) or 0) for m in usage_map.values())
        tot_tok = sum(
            int(m.get("total_tokens", 0) or 0) for m in usage_map.values()
        ) or (in_tok + out_tok)
        return in_tok, out_tok, tot_tok
    if telemetry_cb.has_usage_metadata:
        return (
            telemetry_cb.input_tokens,
            telemetry_cb.output_tokens,
            telemetry_cb.total_tokens,
        )
    return None


def _error_run(
    config_name: str,
    sample: EvalSample,
    run_index: int,
    elapsed: float,
    error_msg: str,
    llm_api_calls: int = 0,
    search_api_calls: int = 0,
) -> RunMetrics:
    return RunMetrics(
        config_name=config_name,
        sample_id=sample.id,
        category=sample.category,
        run_index=run_index,
        task_completed=False,
        citation_accuracy=0.0,
        evidence_coverage=0.0,
        factual_support=None,
        unsupported_claim_rate=None,
        contradiction_detected=None,
        expects_contradiction=sample.expects_contradiction,
        verification_precision=None,
        verification_recall=None,
        latency_seconds=round(elapsed, 4),
        token_source="estimated",
        estimated_tokens=0,
        llm_api_calls=llm_api_calls,
        search_api_calls=search_api_calls,
        api_calls=llm_api_calls,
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
    search_counter = {"calls": 0}
    mock_llm_counter = {"calls": 0}

    def _counting_search(query: str) -> list[SourceEvidence]:
        search_counter["calls"] += 1
        return search_fn(query)

    wrapped_llm = (
        _CountingLLMProxy(llm, mock_llm_counter)
        if llm is not None and not isinstance(llm, Runnable)
        else llm
    )

    is_verified_config = config_name == "multi_agent_with_verification"
    loops = 1
    provider_tokens: tuple[int, int, int] | None = None
    llm_calls = 0

    try:
        with _capture_llm_telemetry() as (usage_cb, telemetry_cb):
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
                findings = run_research(plan, search_fn=_counting_search, llm=wrapped_llm)
                writer_passthrough = VerificationResult(
                    is_sufficient=bool(findings.evidence),
                    confidence=0.5,
                    verified_claims=findings.key_claims,
                )
                report = write_report(plan, findings, writer_passthrough, llm=wrapped_llm)
                verification_for_metrics: VerificationResult | None = None
                retries = 0
                error_msg = None
            elif config_name == "multi_agent_no_verification":
                plan = create_research_plan(sample.query, llm=wrapped_llm)
                findings = run_research(plan, search_fn=_counting_search, llm=wrapped_llm)
                writer_passthrough = VerificationResult(
                    is_sufficient=bool(findings.evidence),
                    confidence=0.6,
                    verified_claims=findings.key_claims,
                )
                report = write_report(plan, findings, writer_passthrough, llm=wrapped_llm)
                verification_for_metrics = None
                retries = 0
                error_msg = None
            elif config_name == "multi_agent_with_verification":
                state = run_research_workflow(
                    query=sample.query,
                    search_fn=_counting_search,
                    llm=wrapped_llm,
                    max_loops=2,
                )
                plan = state.get("plan")
                findings = state.get("findings")
                verification_for_metrics = state.get("verification")
                report = state.get("report")
                loops = int(state.get("loop_count", 1))
                retries = max(0, loops - 1)
                error_msg = state.get("error")
            else:
                raise ValueError(f"Unknown configuration: {config_name}")

        provider_tokens = _extract_provider_tokens(usage_cb, telemetry_cb)
        llm_calls = (
            telemetry_cb.llm_calls if telemetry_cb.llm_calls > 0 else mock_llm_counter["calls"]
        )
    except Exception as exc:
        elapsed_err = time.perf_counter() - start
        return _error_run(
            config_name,
            sample,
            run_index,
            elapsed_err,
            f"{type(exc).__name__}: {exc}",
            llm_api_calls=mock_llm_counter["calls"],
            search_api_calls=search_counter["calls"],
        )

    elapsed = time.perf_counter() - start
    report_text = format_report_markdown(report) if report is not None else ""
    est_in, est_out = estimate_workflow_tokens(
        sample.query,
        plan,
        findings,
        verification_for_metrics,
        report_text,
        config_name=config_name,
        loops=loops,
    )

    token_source: Literal["provider", "estimated"]
    if provider_tokens is not None:
        prov_in, prov_out, prov_tot = provider_tokens
        token_source = "provider"
        cost_usd = estimate_api_cost_usd(
            prov_in, prov_out, input_rate_per_1m, output_rate_per_1m
        )
    else:
        prov_in = prov_out = prov_tot = None
        token_source = "estimated"
        cost_usd = estimate_api_cost_usd(
            est_in, est_out, input_rate_per_1m, output_rate_per_1m
        )

    if is_verified_config and error_msg is None and verification_for_metrics is not None:
        factual_support: float | None = compute_factual_support(verification_for_metrics)
        unsupported_rate: float | None = compute_unsupported_claim_rate(
            verification_for_metrics
        )
        contradictions_list = list(verification_for_metrics.contradictions)
        contradiction_hit: bool | None = len(contradictions_list) > 0
        prec, rec = compute_verification_precision_recall(
            sample.labeled_claims,
            verification_for_metrics,
            use_semantic=use_semantic_matching,
        )
    else:
        factual_support = None
        unsupported_rate = None
        contradictions_list = []
        contradiction_hit = None
        prec, rec = None, None

    retrieved_count = len(findings.evidence) if findings is not None else 0

    return RunMetrics(
        config_name=config_name,
        sample_id=sample.id,
        category=sample.category,
        run_index=run_index,
        task_completed=bool(
            report is not None and bool(report.executive_summary) and error_msg is None
        ),
        citation_accuracy=compute_citation_validity(report, findings),
        evidence_coverage=compute_evidence_coverage(sample.expected_topics, findings),
        factual_support=factual_support,
        unsupported_claim_rate=unsupported_rate,
        contradiction_detected=contradiction_hit,
        expects_contradiction=sample.expects_contradiction,
        verification_precision=prec,
        verification_recall=rec,
        latency_seconds=round(elapsed, 4),
        token_source=token_source,
        provider_input_tokens=prov_in,
        provider_output_tokens=prov_out,
        provider_total_tokens=prov_tot,
        estimated_input_tokens=est_in,
        estimated_output_tokens=est_out,
        estimated_tokens=est_in + est_out,
        estimated_api_cost_usd=cost_usd,
        retries=retries,
        llm_api_calls=llm_calls,
        search_api_calls=search_counter["calls"],
        api_calls=llm_calls,
        retrieved_evidence_count=retrieved_count,
        contradictions=contradictions_list,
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
            row = run.model_dump()
            if isinstance(row.get("contradictions"), list):
                row["contradictions"] = json.dumps(row["contradictions"])
            writer.writerow(row)


def _parse_optional_bool(value: str | None) -> bool | None:
    if value is None or value == "":
        return None
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def load_runs_csv(csv_path: str | Path) -> list[RunMetrics]:
    """Load per-run benchmark records from a benchmark CSV export."""
    path = Path(csv_path)
    runs: list[RunMetrics] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw_contradictions = row.get("contradictions") or ""
            contradictions = json.loads(raw_contradictions) if raw_contradictions else []
            citation_val = row.get("citation_accuracy")
            if citation_val is None or citation_val == "":
                citation_val = row.get("citation_validity", "0.0")
            runs.append(
                RunMetrics(
                    config_name=row["config_name"],
                    sample_id=row.get("sample_id", ""),
                    category=row.get("category", "general"),
                    run_index=int(row.get("run_index") or 1),
                    task_completed=bool(_parse_optional_bool(row.get("task_completed"))),
                    citation_accuracy=float(citation_val),
                    evidence_coverage=float(row.get("evidence_coverage") or 0.0),
                    factual_support=_parse_optional_float(row.get("factual_support")),
                    unsupported_claim_rate=_parse_optional_float(
                        row.get("unsupported_claim_rate")
                    ),
                    contradiction_detected=_parse_optional_bool(
                        row.get("contradiction_detected")
                    ),
                    expects_contradiction=bool(
                        _parse_optional_bool(row.get("expects_contradiction"))
                    ),
                    verification_precision=_parse_optional_float(
                        row.get("verification_precision")
                    ),
                    verification_recall=_parse_optional_float(row.get("verification_recall")),
                    latency_seconds=float(row.get("latency_seconds") or 0.0),
                    token_source=row.get("token_source") or "estimated",
                    provider_input_tokens=_parse_optional_int(row.get("provider_input_tokens")),
                    provider_output_tokens=_parse_optional_int(row.get("provider_output_tokens")),
                    provider_total_tokens=_parse_optional_int(row.get("provider_total_tokens")),
                    estimated_input_tokens=int(row.get("estimated_input_tokens") or 0),
                    estimated_output_tokens=int(row.get("estimated_output_tokens") or 0),
                    estimated_tokens=int(row.get("estimated_tokens") or 0),
                    estimated_api_cost_usd=float(row.get("estimated_api_cost_usd") or 0.0),
                    retries=int(row.get("retries") or 0),
                    llm_api_calls=int(row.get("llm_api_calls") or 0),
                    search_api_calls=int(row.get("search_api_calls") or 0),
                    api_calls=int(row.get("api_calls") or 0),
                    retrieved_evidence_count=int(row.get("retrieved_evidence_count") or 0),
                    contradictions=contradictions,
                    error=row.get("error") or None,
                )
            )
    return runs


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
) -> tuple[list[RunMetrics], dict[str, dict[str, float | None]]]:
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
) -> dict[str, dict[str, float | None]]:
    """Run all three configurations on samples and return aggregated metrics."""
    _, summary = run_checkpointed_benchmark(samples=samples, search_fn=search_fn, llm=llm)
    return summary


def save_summary_json(summary: dict[str, dict[str, float | None]], path: str | Path) -> None:
    """Write aggregated summary statistics to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
