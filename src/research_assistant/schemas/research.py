"""Pydantic models for research planning, findings, and the final report."""

from pydantic import BaseModel, Field

from research_assistant.schemas.evidence import Claim, SourceEvidence


class ResearchTask(BaseModel):
    """A single sub-question and its search queries."""

    task_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    search_queries: list[str] = Field(min_length=1)


class ResearchPlan(BaseModel):
    """Structured plan created by the Planner Agent."""

    original_query: str = Field(min_length=1)
    subtasks: list[ResearchTask] = Field(min_length=1)
    rationale: str = ""


class ResearchFindings(BaseModel):
    """Raw evidence and candidate claims gathered by the Research Agent."""

    summary: str = ""
    evidence: list[SourceEvidence] = Field(default_factory=list)
    key_claims: list[Claim] = Field(default_factory=list)


class Citation(BaseModel):
    """A numbered reference in the final report."""

    index: int = Field(ge=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)


class FinalReport(BaseModel):
    """Structured research report produced by the Report Writer Agent."""

    title: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    sections: list[str] = Field(
        default_factory=list,
        description=(
            "Full Markdown sections, each with a ## Heading followed by 1-2 detailed "
            "paragraphs with inline [1], [2] citations."
        ),
    )
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
