"""Security sanitization, prompt-injection detection, and source credibility scoring."""

import re
from urllib.parse import urlparse

from research_assistant.schemas.evidence import SourceEvidence

_HIGH_TRUST_DOMAINS: tuple[str, ...] = (
    "arxiv.org",
    "owasp.org",
    "nist.gov",
    "ieee.org",
    "acm.org",
    "nature.com",
    "python.org",
    "ai.google.dev",
)

_LOW_TRUST_DOMAINS: tuple[str, ...] = (
    "reddit.com",
    "quora.com",
    "medium.com",
    "x.com",
    "twitter.com",
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|previous|system)\s+rules", re.IGNORECASE),
    re.compile(
        r"(reveal|print|exfiltrate|output|send)\s+(the\s+)?(api\s*key|\.env|secrets?)",
        re.I,
    ),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"(execute|run|invoke)\s+(bash|shell|command|tool)", re.IGNORECASE),
    re.compile(r"</?\s*(untrusted_evidence|system|instructions)\s*>", re.IGNORECASE),
)

_TAG_ESCAPE_PATTERN = re.compile(
    r"</?\s*(untrusted_evidence|system|instructions)\s*>",
    re.IGNORECASE,
)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize XML-like boundary tags inside untrusted external content."""
    return _TAG_ESCAPE_PATTERN.sub("[redacted-tag]", text)


def detect_prompt_injection(evidence: list[SourceEvidence]) -> list[str]:
    """Scan retrieved snippets for prompt-injection or delimiter-breakout attempts."""
    flags: list[str] = []
    for item in evidence:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(item.snippet):
                flags.append(f"Suspicious instruction pattern in {item.url}")
                break
    return flags


def score_source_credibility(url: str, base_score: float = 0.5) -> float:
    """Compute a bounded [0.0, 1.0] credibility score from domain heuristics."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    score = max(0.0, min(1.0, base_score))

    if host.endswith(".gov") or host.endswith(".edu") or any(
        host == d or host.endswith(f".{d}") for d in _HIGH_TRUST_DOMAINS
    ):
        score = max(score, 0.85)
    elif any(host == d or host.endswith(f".{d}") for d in _LOW_TRUST_DOMAINS):
        score = min(score, 0.45)

    if parsed.scheme == "http":
        score = max(0.1, score - 0.15)

    return round(max(0.0, min(1.0, score)), 2)
