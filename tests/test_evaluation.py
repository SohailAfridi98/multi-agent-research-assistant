from pathlib import Path
from typing import Any

import pytest

from research_assistant.agents.researcher import _SynthesizedClaims
from research_assistant.evaluation.evaluator import (
    evaluate_dataset,
    export_runs_csv,
    run_checkpointed_benchmark,
)
from research_assistant.evaluation.metrics import (
    EvalSample,
    LabeledClaim,
    compute_citation_accuracy,
    compute_evidence_coverage,
    compute_factual_support,
    compute_p95,
    compute_unsupported_claim_rate,
    compute_verification_precision_recall,
    load_benchmark_dataset,
)
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import (
    Citation,
    FinalReport,
    ResearchFindings,
    ResearchPlan,
    ResearchTask,
)


class FakeStructured:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def invoke(self, messages: list[Any]) -> Any:
        return self._payload


class FakeEvalLLM:
    def with_structured_output(self, schema: Any) -> FakeStructured:
        if schema is ResearchPlan:
            return FakeStructured(
                ResearchPlan(
                    original_query="Agentic AI security",
                    subtasks=[
                        ResearchTask(
                            task_id="T1",
                            question="What is prompt injection?",
                            search_queries=["prompt injection", "tool misuse"],
                        )
                    ],
                )
            )
        if schema is _SynthesizedClaims:
            return FakeStructured(
                _SynthesizedClaims(
                    summary="Prompt injection and tool misuse are primary risks.",
                    key_claims=[
                        Claim(
                            statement="Prompt injection hijacks agent instructions.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                )
            )
        if schema is VerificationResult:
            return FakeStructured(
                VerificationResult(
                    is_sufficient=True,
                    confidence=0.9,
                    verified_claims=[
                        Claim(
                            statement="Prompt injection hijacks agent instructions.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                    contradictions=["Sources disagree on optimal defense overhead."],
                )
            )
        if schema is FinalReport:
            return FakeStructured(
                FinalReport(
                    title="Agentic AI Security",
                    executive_summary="Prompt injection is a core risk [1].",
                    sections=["## Overview\nDetails [1]."],
                    citations=[
                        Citation(index=1, title="OWASP LLM", url="https://owasp.org/llm")
                    ],
                )
            )
        raise ValueError(f"Unexpected schema: {schema}")


def test_benchmark_dataset_has_30_questions_across_6_categories() -> None:
    dataset = load_benchmark_dataset()
    assert len(dataset) == 30
    categories = {sample.category for sample in dataset}
    assert len(categories) == 6
    for cat in categories:
        assert sum(1 for s in dataset if s.category == cat) == 5
    for sample in dataset:
        assert sample.id
        assert len(sample.reference_findings) >= 1
        assert len(sample.labeled_claims) >= 2


def test_metric_helpers_and_ground_truth_verification() -> None:
    findings = ResearchFindings(
        evidence=[
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet="Prompt injection and tool misuse are critical risks.",
            )
        ]
    )
    report = FinalReport(
        title="Test",
        executive_summary="Summary",
        citations=[
            Citation(index=1, title="OWASP", url="https://owasp.org/llm"),
            Citation(index=2, title="Fake", url="https://bad.example.com"),
        ],
    )
    verification = VerificationResult(
        is_sufficient=True,
        confidence=0.8,
        verified_claims=[
            Claim(
                statement="Prompt injection hijacks agent instructions.",
                source_urls=["https://owasp.org/llm"],
                supported=True,
            ),
            Claim(statement="Unsupported claim", source_urls=[], supported=False),
        ],
        unsupported_claims=["Unsupported claim"],
    )
    labeled = [
        LabeledClaim(
            statement="Prompt injection hijacks agent instructions.",
            label="supported",
        ),
        LabeledClaim(
            statement="Agents are immune to prompt injection.",
            label="unsupported",
        ),
    ]

    assert compute_citation_accuracy(report, findings) == 0.5
    assert compute_evidence_coverage(["prompt injection", "missing"], findings) == 0.5
    assert compute_factual_support(verification) == 0.5
    assert compute_unsupported_claim_rate(verification) == round(1 / 3, 4)
    prec, rec = compute_verification_precision_recall(labeled, verification)
    assert prec == 1.0
    assert rec == 1.0
    assert compute_p95([1.0, 2.0, 3.0, 4.0, 10.0]) == 10.0


def test_evaluate_dataset_compares_all_three_configs() -> None:
    samples = [
        EvalSample(
            id="DEV-01",
            query="Agentic AI security",
            expected_topics=["prompt injection", "tool misuse"],
            expects_contradiction=True,
            labeled_claims=[
                LabeledClaim(
                    statement="Prompt injection hijacks agent instructions.",
                    label="supported",
                )
            ],
        )
    ]

    def fake_search(query: str) -> list[SourceEvidence]:
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet=f"Prompt injection and tool misuse in {query}.",
            )
        ]

    summary = evaluate_dataset(samples, search_fn=fake_search, llm=FakeEvalLLM())

    assert set(summary.keys()) == {
        "single_agent",
        "multi_agent_no_verification",
        "multi_agent_with_verification",
    }
    mv = summary["multi_agent_with_verification"]
    assert mv["task_completion_rate"] == 1.0
    assert mv["citation_accuracy"] == 1.0
    assert mv["contradiction_detection_rate"] == 1.0
    assert mv["verification_precision"] == 1.0
    assert mv["verification_recall"] == 1.0
    assert mv["avg_estimated_tokens"] > 0


def test_checkpoint_resume_and_csv_export(tmp_path: Path) -> None:
    samples = [
        EvalSample(id="R-01", query="Agentic AI security", expected_topics=["prompt injection"]),
        EvalSample(id="R-02", query="Hybrid RAG", expected_topics=["prompt injection"]),
    ]
    call_counter = {"count": 0}

    def counting_search(query: str) -> list[SourceEvidence]:
        call_counter["count"] += 1
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet="Prompt injection overview.",
            )
        ]

    ckpt = tmp_path / "ckpt.jsonl"
    csv_out = tmp_path / "runs.csv"

    runs1, _ = run_checkpointed_benchmark(
        samples=[samples[0]],
        search_fn=counting_search,
        llm=FakeEvalLLM(),
        checkpoint_path=ckpt,
        resume=False,
    )
    assert len(runs1) == 3
    calls_after_first = call_counter["count"]

    runs2, summary2 = run_checkpointed_benchmark(
        samples=samples,
        search_fn=counting_search,
        llm=FakeEvalLLM(),
        checkpoint_path=ckpt,
        resume=True,
    )
    assert len(runs2) == 6
    assert call_counter["count"] == calls_after_first * 2
    assert summary2["single_agent"]["sample_size"] == 2.0

    export_runs_csv(runs2, csv_out)
    assert csv_out.exists()
    assert "R-01" in csv_out.read_text(encoding="utf-8")


def test_evaluate_dataset_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        evaluate_dataset([], search_fn=lambda _: [], llm=FakeEvalLLM())
