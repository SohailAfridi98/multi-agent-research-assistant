"""Shared LangGraph state definition for the multi-agent research workflow."""

from typing import TypedDict

from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import FinalReport, ResearchFindings, ResearchPlan


class ResearchState(TypedDict, total=False):
    """State passed between LangGraph nodes during a research run."""

    query: str
    plan: ResearchPlan | None
    findings: ResearchFindings | None
    verification: VerificationResult | None
    report: FinalReport | None
    loop_count: int
    max_loops: int
    error: str | None


def create_initial_state(query: str, max_loops: int = 2) -> ResearchState:
    """Build a clean initial ResearchState with safe defaults."""
    if max_loops < 1:
        raise ValueError("max_loops must be at least 1.")
    return ResearchState(
        query=query,
        plan=None,
        findings=None,
        verification=None,
        report=None,
        loop_count=0,
        max_loops=max_loops,
        error=None,
    )
