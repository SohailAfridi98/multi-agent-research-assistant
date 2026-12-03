from typing import Any

from research_assistant.agents.researcher import (
    _SynthesizedClaims,
    deduplicate_evidence,
    run_research,
)
from research_assistant.schemas.evidence import Claim, SourceEvidence
from research_assistant.schemas.research import ResearchPlan, ResearchTask


class FakeStructuredLLM:
    def __init__(self, result: _SynthesizedClaims) -> None:
        self._result = result

    def invoke(self, messages: list[Any]) -> _SynthesizedClaims:
        return self._result


class FakeLLM:
    def __init__(self, structured: FakeStructuredLLM) -> None:
        self._structured = structured

    def with_structured_output(self, schema: Any) -> FakeStructuredLLM:
        return self._structured


def test_deduplicate_evidence_normalizes_trailing_slash() -> None:
    items = [
        SourceEvidence(url="https://example.com/a/", title="A1", snippet="First"),
        SourceEvidence(url="https://example.com/a", title="A2", snippet="Duplicate"),
        SourceEvidence(url="https://example.com/b", title="B", snippet="Second"),
    ]
    deduped = deduplicate_evidence(items)
    assert len(deduped) == 2
    assert deduped[0].title == "A1"
    assert deduped[1].url == "https://example.com/b"


def test_run_research_collects_and_synthesizes() -> None:
    plan = ResearchPlan(
        original_query="Agentic AI security",
        subtasks=[
            ResearchTask(
                task_id="T1",
                question="What is prompt injection?",
                search_queries=["prompt injection", "failing query"],
            )
        ],
    )

    def fake_search(query: str) -> list[SourceEvidence]:
        if query == "failing query":
            raise TimeoutError("Simulated search timeout")
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM Top 10",
                snippet="Prompt injection manipulates LLM behavior via untrusted inputs.",
            )
        ]

    expected = _SynthesizedClaims(
        summary="Prompt injection is a key vulnerability.",
        key_claims=[
            Claim(
                statement="Prompt injection manipulates LLM behavior via untrusted inputs.",
                source_urls=["https://owasp.org/llm"],
                supported=False,
            )
        ],
    )
    fake_llm = FakeLLM(FakeStructuredLLM(expected))

    findings = run_research(plan, search_fn=fake_search, llm=fake_llm)

    assert len(findings.evidence) == 1
    assert findings.evidence[0].subtask_id == "T1"
    assert len(findings.key_claims) == 1
    assert findings.key_claims[0].source_urls == ["https://owasp.org/llm"]


def test_run_research_handles_empty_results() -> None:
    plan = ResearchPlan(
        original_query="Unknown topic",
        subtasks=[
            ResearchTask(task_id="T1", question="Any info?", search_queries=["no results"])
        ],
    )
    fake_llm = FakeLLM(FakeStructuredLLM(_SynthesizedClaims()))

    findings = run_research(plan, search_fn=lambda _: [], llm=fake_llm)

    assert findings.evidence == []
    assert findings.key_claims == []
    assert "No supporting evidence" in findings.summary
