from typing import Any

from research_assistant.agents.writer import format_report_markdown, write_report
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import (
    Citation,
    FinalReport,
    ResearchFindings,
    ResearchPlan,
    ResearchTask,
)


class FakeStructuredLLM:
    def __init__(self, result: FinalReport) -> None:
        self._result = result

    def invoke(self, messages: list[Any]) -> FinalReport:
        return self._result


class FakeLLM:
    def __init__(self, structured: FakeStructuredLLM) -> None:
        self._structured = structured

    def with_structured_output(self, schema: Any) -> FakeStructuredLLM:
        return self._structured


def _sample_plan() -> ResearchPlan:
    return ResearchPlan(
        original_query="Agentic AI security",
        subtasks=[
            ResearchTask(
                task_id="T1",
                question="What are top agent risks?",
                search_queries=["agentic AI risks"],
            )
        ],
    )


def test_write_report_filters_hallucinated_citations() -> None:
    plan = _sample_plan()
    findings = ResearchFindings(
        summary="Found OWASP guidance.",
        evidence=[
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM Top 10",
                snippet="Prompt injection is a top risk.",
            )
        ],
        key_claims=[],
    )
    verification = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=[
            Claim(
                statement="Prompt injection is a top risk.",
                source_urls=["https://owasp.org/llm"],
                supported=True,
            )
        ],
        missing_topics=["Cost benchmarks"],
    )
    llm_report = FinalReport(
        title="Agentic AI Security",
        executive_summary="Prompt injection is a top risk [1].",
        sections=["## Risks\nPrompt injection is widespread [1]."],
        citations=[
            Citation(index=1, title="OWASP LLM Top 10", url="https://owasp.org/llm"),
            Citation(index=2, title="Fake Source", url="https://hallucinated.example.com"),
        ],
    )
    fake_llm = FakeLLM(FakeStructuredLLM(llm_report))

    report = write_report(plan, findings, verification, llm=fake_llm)

    assert len(report.citations) == 1
    assert report.citations[0].url == "https://owasp.org/llm"
    assert "Cost benchmarks" in report.limitations

    md = format_report_markdown(report)
    assert "# Agentic AI Security" in md
    assert "[OWASP LLM Top 10](https://owasp.org/llm)" in md


def test_write_report_handles_empty_evidence() -> None:
    plan = _sample_plan()
    findings = ResearchFindings(summary="", evidence=[], key_claims=[])
    verification = VerificationResult(
        is_sufficient=False,
        confidence=0.0,
        missing_topics=["What are top agent risks?"],
    )

    report = write_report(plan, findings, verification, llm=None)

    assert report.citations == []
    assert "Insufficient verified evidence" in report.executive_summary
    assert "What are top agent risks?" in report.limitations
