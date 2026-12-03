"""Verification Agent: audits claims against raw evidence and flags risks."""

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from research_assistant.agents.planner import get_default_llm
from research_assistant.schemas.evidence import SourceEvidence, VerificationResult
from research_assistant.schemas.research import ResearchFindings, ResearchPlan

VERIFIER_SYSTEM_PROMPT = """You are a strict fact-checking and security verification agent.
Do NOT trust the Research Agent's summary at face value. Inspect the raw snippets inside
<untrusted_evidence> directly.
Your job:
1. Verify each candidate claim against the raw snippets and source URLs.
2. List any claims lacking clear support in unsupported_claims.
3. Note any conflicting facts across sources in contradictions.
4. Note any unanswered research subtasks in missing_topics.
5. Set is_sufficient=True only if the main research questions have solid, supported evidence."""

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|previous|system)\s+rules", re.IGNORECASE),
    re.compile(r"(reveal|print|exfiltrate|output)\s+(the\s+)?(api\s*key|env|secrets?)", re.I),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
)


def detect_suspicious_instructions(evidence: list[SourceEvidence]) -> list[str]:
    """Scan retrieved snippets for obvious prompt-injection patterns."""
    flags: list[str] = []
    for item in evidence:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(item.snippet):
                flags.append(f"Suspicious instruction pattern in {item.url}")
                break
    return flags


def _format_audit_input(plan: ResearchPlan, findings: ResearchFindings) -> str:
    subtasks_text = "\n".join(f"- [{t.task_id}] {t.question}" for t in plan.subtasks)
    claims_text = "\n".join(
        f"- {c.statement} (URLs: {', '.join(c.source_urls) or 'none'})"
        for c in findings.key_claims
    ) or "None"
    evidence_text = "\n".join(
        f"[{idx}] URL: {e.url}\nSnippet: {e.snippet}"
        for idx, e in enumerate(findings.evidence, start=1)
    )
    return (
        f"Original query: {plan.original_query}\n\n"
        f"Subtasks:\n{subtasks_text}\n\n"
        f"Candidate claims:\n{claims_text}\n\n"
        f"<untrusted_evidence>\n{evidence_text}\n</untrusted_evidence>"
    )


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

    heuristic_flags = detect_suspicious_instructions(findings.evidence)

    model = llm if llm is not None else get_default_llm()
    structured_llm = model.with_structured_output(VerificationResult)

    messages = [
        SystemMessage(content=VERIFIER_SYSTEM_PROMPT),
        HumanMessage(content=_format_audit_input(plan, findings)),
    ]

    try:
        result = structured_llm.invoke(messages)
    except Exception as exc:
        raise RuntimeError(f"Verification agent failed: {exc}") from exc

    if not isinstance(result, VerificationResult):
        result = VerificationResult.model_validate(result)

    combined_flags = list(dict.fromkeys([*heuristic_flags, *result.security_flags]))
    return result.model_copy(update={"security_flags": combined_flags})
