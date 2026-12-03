"""Verification Agent: audits claims against raw evidence and flags risks."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from research_assistant.agents.planner import get_default_llm
from research_assistant.agents.security import (
    detect_prompt_injection,
    sanitize_untrusted_text,
    score_source_credibility,
)
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import ResearchFindings, ResearchPlan

VERIFIER_SYSTEM_PROMPT = """You are a strict fact-checking and security verification agent.
Do NOT trust the Research Agent's summary at face value. Inspect the raw snippets inside
<untrusted_evidence> directly.
Your job:
1. Verify each candidate claim against the raw snippets and source URLs.
2. List any claims lacking clear support in unsupported_claims and mark them supported=False.
3. Actively compare snippets across sources for conflicting facts, diverging empirical
   findings, competing benchmark results, or studies reaching opposing conclusions (e.g.,
   one study reporting gains while another reports degradation, bias, or lower performance).
   Record each concrete disagreement in `contradictions`, naming both sides and their sources;
   do not leave `contradictions` empty when sources document conflicting evidence.
4. Note any unanswered research subtasks in missing_topics.
5. Set is_sufficient=True only if the main research questions have solid, supported evidence."""


def detect_suspicious_instructions(evidence: list[SourceEvidence]) -> list[str]:
    """Backward-compatible wrapper for prompt-injection detection."""
    return detect_prompt_injection(evidence)


def _format_audit_input(plan: ResearchPlan, findings: ResearchFindings) -> str:
    subtasks_text = "\n".join(f"- [{t.task_id}] {t.question}" for t in plan.subtasks)
    claims_text = "\n".join(
        f"- {c.statement} (URLs: {', '.join(c.source_urls) or 'none'})"
        for c in findings.key_claims
    ) or "None"
    evidence_text = "\n".join(
        f"[{idx}] Title: {sanitize_untrusted_text(e.title or 'Untitled')} | "
        f"URL: {e.url} (credibility={e.credibility_score:.2f}"
        f"{f', date={e.published_date}' if e.published_date else ''})\n"
        f"Snippet: {sanitize_untrusted_text(e.snippet)}"
        for idx, e in enumerate(findings.evidence, start=1)
    )
    return (
        f"Original query: {plan.original_query}\n\n"
        f"Subtasks:\n{subtasks_text}\n\n"
        f"Candidate claims:\n{claims_text}\n\n"
        f"<untrusted_evidence>\n{evidence_text}\n</untrusted_evidence>"
    )


def _enforce_claim_grounding(
    claims: list[Claim],
    valid_urls: set[str],
    unsupported: list[str],
) -> tuple[list[Claim], list[str]]:
    """Demote any claim whose source_urls are empty or absent from retrieved evidence."""
    checked_claims: list[Claim] = []
    updated_unsupported = list(unsupported)

    for claim in claims:
        matching_urls = [u for u in claim.source_urls if u.strip().rstrip("/") in valid_urls]
        if claim.supported and not matching_urls:
            checked_claims.append(
                claim.model_copy(
                    update={
                        "supported": False,
                        "source_urls": [],
                        "notes": "No valid retrieved source URL matched this claim.",
                    }
                )
            )
            if claim.statement not in updated_unsupported:
                updated_unsupported.append(claim.statement)
        else:
            checked_claims.append(claim.model_copy(update={"source_urls": matching_urls}))

    return checked_claims, updated_unsupported


def verify_findings(
    plan: ResearchPlan,
    findings: ResearchFindings,
    llm: Any | None = None,
) -> VerificationResult:
    """Verify whether collected findings adequately and safely support the plan."""
    if not findings.evidence:
        return VerificationResult(
            is_sufficient=False,
            confidence=0.0,
            missing_topics=[task.question for task in plan.subtasks],
            feedback="No evidence was collected to verify.",
        )

    scored_evidence = [
        e.model_copy(
            update={"credibility_score": score_source_credibility(e.url, e.credibility_score)}
        )
        for e in findings.evidence
    ]
    scored_findings = findings.model_copy(update={"evidence": scored_evidence})
    heuristic_flags = detect_prompt_injection(scored_evidence)

    model = llm if llm is not None else get_default_llm()
    structured_llm = model.with_structured_output(VerificationResult)

    messages = [
        SystemMessage(content=VERIFIER_SYSTEM_PROMPT),
        HumanMessage(content=_format_audit_input(plan, scored_findings)),
    ]

    try:
        result = structured_llm.invoke(messages)
    except Exception as exc:
        raise RuntimeError(f"Verification agent failed: {exc}") from exc

    if not isinstance(result, VerificationResult):
        result = VerificationResult.model_validate(result)

    valid_urls = {e.url.strip().rstrip("/") for e in scored_evidence}
    checked_claims, updated_unsupported = _enforce_claim_grounding(
        result.verified_claims,
        valid_urls=valid_urls,
        unsupported=result.unsupported_claims,
    )
    combined_flags = list(dict.fromkeys([*heuristic_flags, *result.security_flags]))

    return result.model_copy(
        update={
            "verified_claims": checked_claims,
            "unsupported_claims": updated_unsupported,
            "security_flags": combined_flags,
        }
    )
