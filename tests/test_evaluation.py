from typing import Any

import pytest

from research_assistant.agents.researcher import _SynthesizedClaims
from research_assistant.evaluation.evaluator import evaluate_dataset
from research_assistant.evaluation.metrics import (
    EvalSample,
    compute_citation_accuracy,
    compute_evidence_coverage,
    compute_factual_support,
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
                            statement="Prompt injection hijacks instructions.",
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
                            statement="Prompt injection hijacks instructions.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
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


def test_metric_helpers() -> None:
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
            Claim(statement="C1", source_urls=["https://owasp.org/llm"], supported=True),
            Claim(statement="C2", source_urls=[], supported=False),
        ],
    )

    assert compute_citation_accuracy(report, findings) == 0.5
    assert compute_evidence_coverage(["prompt injection", "missing"], findings) == 0.5
    assert compute_factual_support(verification) == 0.5


def test_evaluate_dataset_compares_all_three_configs() -> None:
    samples = [
        EvalSample(
            query="Agentic AI security",
            expected_topics=["prompt injection", "tool misuse"],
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
    assert summary["multi_agent_with_verification"]["task_completion_rate"] == 1.0
    assert summary["multi_agent_with_verification"]["citation_accuracy"] == 1.0


def test_evaluate_dataset_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        evaluate_dataset([], search_fn=lambda _: [], llm=FakeEvalLLM())
