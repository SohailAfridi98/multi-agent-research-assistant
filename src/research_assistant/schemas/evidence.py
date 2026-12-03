"""Pydantic models for collected evidence, claims, and verification results."""

from pydantic import BaseModel, Field


class SourceEvidence(BaseModel):
    """A single piece of evidence retrieved from a web page or document."""

    url: str = Field(min_length=1, description="Source URL or document identifier.")
    title: str = Field(default="", description="Title of the source.")
    snippet: str = Field(min_length=1, description="Relevant excerpt from the source.")
    subtask_id: str | None = Field(default=None, description="ID of the related subtask.")
    published_date: str | None = Field(
        default=None, description="Publication date if available."
    )
    credibility_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Estimated reliability score between 0.0 and 1.0.",
    )


class Claim(BaseModel):
    """A factual claim paired with its supporting source URLs."""

    statement: str = Field(min_length=1)
    source_urls: list[str] = Field(default_factory=list)
    supported: bool = False
    notes: str = ""


class VerificationResult(BaseModel):
    """Structured audit produced by the Verification Agent."""

    is_sufficient: bool
    confidence: float = Field(ge=0.0, le=1.0)
    verified_claims: list[Claim] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit list of conflicting facts, diverging empirical findings, "
            "competing benchmark conclusions, or opposing study results across "
            "sources (including debates where some studies report gains while "
            "others report degradation, bias, or no advantage). Leave empty only "
            "when retrieved sources broadly agree."
        ),
    )
    security_flags: list[str] = Field(default_factory=list)
    missing_topics: list[str] = Field(default_factory=list)
    feedback: str = ""
