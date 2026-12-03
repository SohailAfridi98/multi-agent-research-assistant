import pytest
from pydantic import ValidationError

from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import Citation, FinalReport, ResearchPlan, ResearchTask


def test_research_plan_valid() -> None:
    plan = ResearchPlan(
        original_query="What are the main risks in Agentic AI?",
        subtasks=[
            ResearchTask(
                task_id="T1",
                question="What prompt-injection risks affect AI agents?",
                search_queries=["agentic AI prompt injection risks"],
            )
        ],
    )
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].task_id == "T1"


def test_research_plan_requires_subtasks() -> None:
    with pytest.raises(ValidationError):
        ResearchPlan(original_query="Empty plan", subtasks=[])


def test_evidence_credibility_bounds() -> None:
    ev = SourceEvidence(
        url="https://example.com/article",
        title="Agent Security",
        snippet="Prompt injection can hijack tool calls.",
        credibility_score=0.85,
    )
    assert ev.credibility_score == 0.85

    with pytest.raises(ValidationError):
        SourceEvidence(
            url="https://example.com/bad",
            snippet="Invalid score",
            credibility_score=1.5,
        )


def test_verification_and_report_schemas() -> None:
    claim = Claim(
        statement="Indirect prompt injection hides instructions in retrieved text.",
        source_urls=["https://example.com/article"],
        supported=True,
    )
    verification = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=[claim],
    )
    report = FinalReport(
        title="Agentic AI Security Report",
        executive_summary="Overview of key risks and mitigations.",
        sections=["## Prompt Injection\nIndirect prompt injection is a primary threat."],
        citations=[Citation(index=1, title="Agent Security", url="https://example.com/article")],
        limitations=["Limited to public sources."],
    )
    assert verification.is_sufficient is True
    assert report.citations[0].index == 1
