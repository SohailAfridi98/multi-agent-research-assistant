from typing import Any

from research_assistant.agents.researcher import _SynthesizedClaims
from research_assistant.graph.workflow import run_research_workflow
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import Citation, FinalReport, ResearchPlan, ResearchTask


class FakeStructuredRunnable:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def invoke(self, messages: list[Any]) -> Any:
        return self._handler(messages)


class FakeMultiAgentLLM:
    """Returns schema-appropriate responses for Planner, Researcher, Verifier, and Writer."""

    def __init__(self, verify_sequence: list[bool]) -> None:
        self._verify_sequence = verify_sequence
        self._verify_idx = 0

    def with_structured_output(self, schema: Any) -> FakeStructuredRunnable:
        if schema is ResearchPlan:
            return FakeStructuredRunnable(
                lambda _: ResearchPlan(
                    original_query="Agentic AI security",
                    subtasks=[
                        ResearchTask(
                            task_id="T1",
                            question="What is prompt injection?",
                            search_queries=["prompt injection"],
                        )
                    ],
                )
            )
        if schema is _SynthesizedClaims:
            return FakeStructuredRunnable(
                lambda _: _SynthesizedClaims(
                    summary="Prompt injection hijacks agent instructions.",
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
            def _verify(_: list[Any]) -> VerificationResult:
                sufficient = self._verify_sequence[
                    min(self._verify_idx, len(self._verify_sequence) - 1)
                ]
                self._verify_idx += 1
                return VerificationResult(
                    is_sufficient=sufficient,
                    confidence=0.9 if sufficient else 0.3,
                    verified_claims=[
                        Claim(
                            statement="Prompt injection hijacks agent instructions.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                    missing_topics=[] if sufficient else ["Mitigation strategies"],
                )

            return FakeStructuredRunnable(_verify)
        if schema is FinalReport:
            return FakeStructuredRunnable(
                lambda _: FinalReport(
                    title="Agentic AI Security",
                    executive_summary="Prompt injection is a primary threat [1].",
                    sections=["## Threats\nPrompt injection hijacks instructions [1]."],
                    citations=[
                        Citation(index=1, title="OWASP LLM", url="https://owasp.org/llm")
                    ],
                )
            )
        raise ValueError(f"Unexpected schema: {schema}")


def _fake_search(query: str) -> list[SourceEvidence]:
    return [
        SourceEvidence(
            url="https://owasp.org/llm",
            title="OWASP LLM",
            snippet=f"Evidence for {query}",
        )
    ]


def test_workflow_single_pass_sufficient() -> None:
    llm = FakeMultiAgentLLM(verify_sequence=[True])
    result = run_research_workflow(
        "Agentic AI security",
        search_fn=_fake_search,
        llm=llm,
        max_loops=2,
    )

    assert result["error"] is None
    assert result["loop_count"] == 1
    assert result["report"] is not None
    assert result["report"].title == "Agentic AI Security"
    assert len(result["report"].citations) == 1


def test_workflow_retries_once_then_completes() -> None:
    llm = FakeMultiAgentLLM(verify_sequence=[False, True])
    seen_queries: list[str] = []

    def tracking_search(query: str) -> list[SourceEvidence]:
        seen_queries.append(query)
        return _fake_search(query)

    result = run_research_workflow(
        "Agentic AI security",
        search_fn=tracking_search,
        llm=llm,
        max_loops=3,
    )

    assert result["loop_count"] == 2
    assert "Mitigation strategies" in seen_queries
    assert result["report"] is not None


def test_workflow_respects_max_loops_limit() -> None:
    llm = FakeMultiAgentLLM(verify_sequence=[False, False, False])
    result = run_research_workflow(
        "Agentic AI security",
        search_fn=_fake_search,
        llm=llm,
        max_loops=2,
    )

    assert result["loop_count"] == 2
    assert result["report"] is not None
    assert "Mitigation strategies" in result["report"].limitations


def test_workflow_handles_planner_error_gracefully() -> None:
    llm = FakeMultiAgentLLM(verify_sequence=[True])
    result = run_research_workflow("   ", search_fn=_fake_search, llm=llm, max_loops=2)

    assert result["error"] is not None
    assert result["report"] is not None
    assert "execution error" in result["report"].executive_summary
