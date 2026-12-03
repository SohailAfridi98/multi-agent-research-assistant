"""Evaluation metrics for comparing research assistant configurations."""

from pydantic import BaseModel, Field

from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import FinalReport, ResearchFindings


class EvalSample(BaseModel):
    """A single benchmark question with expected topics and optional reference URLs."""

    query: str = Field(min_length=1)
    expected_topics: list[str] = Field(default_factory=list)


class RunMetrics(BaseModel):
    """Measured quality, latency, and token metrics for one run."""

    config_name: str
    task_completed: bool
    citation_accuracy: float = Field(ge=0.0, le=1.0)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    factual_support: float = Field(ge=0.0, le=1.0)
    latency_seconds: float = Field(ge=0.0)
    estimated_tokens: int = Field(ge=0)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for offline/cross-provider comparison."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def compute_citation_accuracy(
    report: FinalReport | None,
    findings: ResearchFindings | None,
) -> float:
    """Fraction of report citations whose URLs exist in retrieved evidence."""
    if report is None or not report.citations or findings is None or not findings.evidence:
        return 0.0
    valid_urls = {item.url.strip().rstrip("/") for item in findings.evidence}
    matched = sum(
        1 for cit in report.citations if cit.url.strip().rstrip("/") in valid_urls
    )
    return round(matched / len(report.citations), 4)


def compute_evidence_coverage(
    expected_topics: list[str],
    findings: ResearchFindings | None,
) -> float:
    """Fraction of expected topics mentioned in retrieved evidence snippets or titles."""
    if not expected_topics:
        return 1.0
    if findings is None or not findings.evidence:
        return 0.0
    corpus = " ".join(f"{e.title} {e.snippet}".lower() for e in findings.evidence)
    covered = sum(1 for topic in expected_topics if topic.lower() in corpus)
    return round(covered / len(expected_topics), 4)


def compute_factual_support(verification: VerificationResult | None) -> float:
    """Fraction of verified claims marked as supported."""
    if verification is None or not verification.verified_claims:
        return 0.0
    supported = sum(1 for claim in verification.verified_claims if claim.supported)
    return round(supported / len(verification.verified_claims), 4)
