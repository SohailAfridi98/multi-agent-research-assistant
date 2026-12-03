"""Report Writer Agent: produces a cited FinalReport from verified findings."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from research_assistant.agents.planner import get_default_llm
from research_assistant.schemas.evidence import VerificationResult
from research_assistant.schemas.research import (
    Citation,
    FinalReport,
    ResearchFindings,
    ResearchPlan,
)

WRITER_SYSTEM_PROMPT = """You are a technical research writer.
Write a clear, well-structured research report using ONLY the verified claims and
available sources provided below.
Rules:
1. Reference sources using numbered citations [1], [2], etc. matching the source list.
2. Never invent URLs, statistics, or claims that are not in the verified claims.
3. Explicitly note any missing topics or contradictions in the limitations list.
4. Every item in `sections` MUST contain both a `## Section Title` AND 1-2 full
   explanatory paragraphs with inline citations (never titles alone)."""


def _build_writer_prompt(
    plan: ResearchPlan,
    findings: ResearchFindings,
    verification: VerificationResult,
) -> str:
    claims_text = "\n".join(
        f"- {c.statement} (Sources: {', '.join(c.source_urls) or 'none'})"
        for c in verification.verified_claims
        if c.supported
    ) or "No verified claims."

    sources_text = "\n".join(
        f"[{idx}] {item.title or 'Untitled'} - {item.url}"
        for idx, item in enumerate(findings.evidence, start=1)
    ) or "No sources."

    gaps = verification.missing_topics + verification.contradictions
    gaps_text = "\n".join(f"- {g}" for g in gaps) or "None."

    return (
        f"Research question: {plan.original_query}\n\n"
        f"Verified claims:\n{claims_text}\n\n"
        f"Available sources:\n{sources_text}\n\n"
        f"Known gaps / contradictions:\n{gaps_text}"
    )


def write_report(
    plan: ResearchPlan,
    findings: ResearchFindings,
    verification: VerificationResult,
    llm: Any | None = None,
) -> FinalReport:
    """Generate a structured FinalReport strictly from verified findings."""
    valid_urls = {item.url.strip().rstrip("/"): item for item in findings.evidence}

    if not verification.verified_claims and not findings.evidence:
        return FinalReport(
            title=f"Research Report: {plan.original_query}",
            executive_summary="Insufficient verified evidence was found to answer the query.",
            sections=[],
            citations=[],
            limitations=verification.missing_topics or ["No supporting sources retrieved."],
        )

    model = llm if llm is not None else get_default_llm()
    structured_llm = model.with_structured_output(FinalReport)

    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        HumanMessage(content=_build_writer_prompt(plan, findings, verification)),
    ]

    try:
        report = structured_llm.invoke(messages)
    except Exception as exc:
        raise RuntimeError(f"Report writer agent failed: {exc}") from exc

    if not isinstance(report, FinalReport):
        report = FinalReport.model_validate(report)

    filtered_citations: list[Citation] = []
    for idx, cit in enumerate(report.citations, start=1):
        normalized = cit.url.strip().rstrip("/")
        if normalized in valid_urls:
            filtered_citations.append(
                Citation(index=len(filtered_citations) + 1, title=cit.title, url=cit.url)
            )
        elif idx == 0:
            continue

    combined_limitations = list(
        dict.fromkeys(
            [*report.limitations, *verification.missing_topics, *verification.contradictions]
        )
    )

    return report.model_copy(
        update={
            "citations": filtered_citations,
            "limitations": combined_limitations,
        }
    )


def format_report_markdown(report: FinalReport) -> str:
    """Render a FinalReport as clean Markdown."""
    parts = [f"# {report.title}", "", f"## Executive Summary\n{report.executive_summary}"]
    for section in report.sections:
        parts.append(f"\n{section}")
    if report.citations:
        cites = "\n".join(f"{c.index}. [{c.title}]({c.url})" for c in report.citations)
        parts.append(f"\n## Citations\n{cites}")
    if report.limitations:
        lims = "\n".join(f"- {item}" for item in report.limitations)
        parts.append(f"\n## Limitations\n{lims}")
    return "\n".join(parts)
