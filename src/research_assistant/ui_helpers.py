"""Pure UI formatting and export helpers driven strictly by real backend state."""

import html
import re
import tempfile
from typing import Any

import pymupdf

from research_assistant.agents.writer import format_report_markdown
from research_assistant.evaluation.metrics import estimate_tokens
from research_assistant.schemas.research import FinalReport


def render_hero_html(mode: str = "Web") -> str:
    """Render header banner synced with the active research mode."""
    mode_desc = {
        "Web": "Live Tavily Web Search · LangGraph · Gemini Structured Outputs",
        "PDF": "Local PyMuPDF + Hybrid FAISS/BM25 Retrieval · LangGraph · Gemini",
        "Hybrid (Web + PDF)": "Combined Tavily Web + Hybrid PDF Retrieval · LangGraph · Gemini",
    }.get(mode, "LangGraph Orchestration · Gemini · Tavily · FAISS + BM25")
    return (
        '<div class="hero-banner">'
        '<div class="hero-top">'
        '<div class="hero-title">Multi-Agent Research Assistant</div>'
        f'<span class="mode-pill">Mode: {html.escape(mode)}</span>'
        "</div>"
        f'<div class="hero-sub">{html.escape(mode_desc)}</div>'
        "</div>"
    )


def render_stats_html(
    state: dict[str, Any] | None = None,
    duration_seconds: float | None = None,
    report_markdown: str = "",
) -> str:
    """Render compact statistics strip from real execution state only."""
    st = state or {}
    findings = st.get("findings")
    verification = st.get("verification")
    report = st.get("report")

    discovered = str(len(findings.evidence)) if findings is not None else "—"
    used = str(len(report.citations)) if report is not None else "—"
    if verification is not None:
        claims_eval = str(
            len(verification.verified_claims) + len(verification.unsupported_claims)
        )
    else:
        claims_eval = "—"
    loops = str(st.get("loop_count", 0)) if st else "—"
    duration = f"{duration_seconds:.1f}s" if duration_seconds is not None else "—"
    tokens = str(estimate_tokens(report_markdown)) if report_markdown.strip() else "—"

    metrics = [
        ("Sources Discovered", discovered),
        ("Sources Used", used),
        ("Claims Evaluated", claims_eval),
        ("Duration", duration),
        ("Research Loops", loops),
        ("Est. Report Tokens", tokens),
    ]
    cards = "".join(
        f'<div class="stat-card">'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-value">{val}</div>'
        f"</div>"
        for label, val in metrics
    )
    return f'<div class="stats-grid">{cards}</div>'


def format_reader_markdown(report: FinalReport) -> str:
    """Enhance report Markdown with a Table of Contents and clickable inline citations."""
    base_md = format_report_markdown(report)
    cite_map = {c.index: c.url for c in report.citations}

    def _link_citation(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        url = cite_map.get(idx)
        if url and url.startswith(("http://", "https://")):
            return f"[[{idx}]]({url})"
        return match.group(0)

    linked_md = re.sub(r"\[(\d+)\](?!\()", _link_citation, base_md)
    headings = re.findall(r"^##\s+(.+)$", linked_md, flags=re.MULTILINE)
    if not headings:
        return linked_md

    toc_lines = ["**Table of Contents**"]
    for h in headings:
        toc_lines.append(f"- {h.strip()}")
    toc_block = "\n".join(toc_lines)

    lines = linked_md.splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join([lines[0], "", toc_block, "", *lines[1:]])
    return f"{toc_block}\n\n{linked_md}"


def format_interactive_citations(state: dict[str, Any]) -> str:
    """Format rich citations with source type, date, snippet, and grounded status."""
    findings = state.get("findings")
    verification = state.get("verification")
    report = state.get("report")

    if findings is None or not findings.evidence:
        return "*No sources retrieved yet.*"

    verified_urls: set[str] = set()
    if verification is not None:
        for claim in verification.verified_claims:
            if claim.supported:
                for u in claim.source_urls:
                    verified_urls.add(u.strip().rstrip("/"))

    used_urls = (
        {c.url.strip().rstrip("/") for c in report.citations}
        if report is not None
        else set()
    )

    blocks: list[str] = ["### Source Citations & Evidence Grounding"]
    for idx, ev in enumerate(findings.evidence, start=1):
        norm = ev.url.strip().rstrip("/")
        source_type = "PDF Document" if ev.url.startswith("pdf://") else "Web Source"
        pub_date = ev.published_date or "Not provided"
        is_verified = norm in verified_urls
        status = "Verified (supports verified claim)" if is_verified else "Retrieved (unverified)"
        used_badge = "Cited in Report" if norm in used_urls else "Background Evidence"
        title = ev.title or ev.url
        url_display = (
            f"[{ev.url}]({ev.url})"
            if ev.url.startswith(("http://", "https://"))
            else f"`{ev.url}`"
        )
        snippet = ev.snippet[:320] + ("..." if len(ev.snippet) > 320 else "")
        blocks.append(
            f"#### [{idx}] {title}\n"
            f"- **URL / Ref**: {url_display}\n"
            f"- **Type**: {source_type} | **Published**: {pub_date}\n"
            f"- **Verification**: `{status}` | **Usage**: `{used_badge}`\n"
            f"- **Supporting Evidence**: {snippet}"
        )
    return "\n\n".join(blocks)


def format_execution_timeline(
    timeline: list[dict[str, Any]],
    state: dict[str, Any],
) -> str:
    """Format real LangGraph execution timeline, tool calls, retries, and security flags."""
    lines = ["### Live Agent Execution Timeline"]
    if not timeline:
        lines.append("*No agent events recorded yet.*")
    else:
        for step in timeline:
            lines.append(
                f"- **{step['agent']}** — `{step['status']}` "
                f"({step['duration_s']:.2f}s) | Tool: `{step['tool']}`\n"
                f"  - *Input*: {step['input_summary']}\n"
                f"  - *Output*: {step['output_summary']}"
            )

    verification = state.get("verification")
    if verification is not None:
        lines.append("")
        lines.append("### Verification & Security Audit")
        lines.append(
            f"- **Confidence Score**: `{verification.confidence:.0%}` "
            "(Verifier LLM assessment of evidence coverage & claim grounding)"
        )
        lines.append(f"- **Sufficient Evidence**: `{verification.is_sufficient}`")
        if verification.security_flags:
            lines.append(f"- **Security Flags ({len(verification.security_flags)})**:")
            for flag in verification.security_flags:
                lines.append(f"  - {flag}")
        else:
            lines.append("- **Security Flags**: None detected")

    if state.get("error"):
        lines.append(f"\n**Execution Error**: `{state['error']}`")

    return "\n".join(lines)


def write_report_markdown_file(markdown_text: str) -> str | None:
    """Write report Markdown to a temp .md file for Gradio download."""
    if not markdown_text or not markdown_text.strip():
        return None
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".md",
        prefix="research_report_",
        delete=False,
        encoding="utf-8",
    )
    tmp.write(markdown_text)
    tmp.close()
    return tmp.name


def write_report_pdf_file(markdown_text: str) -> str | None:
    """Render report text to a clean multi-page PDF using PyMuPDF."""
    if not markdown_text or not markdown_text.strip():
        return None
    tmp = tempfile.NamedTemporaryFile(
        suffix=".pdf",
        prefix="research_report_",
        delete=False,
    )
    pdf_path = tmp.name
    tmp.close()

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    margin = 50
    y = margin
    max_y = 842 - margin

    for raw_line in markdown_text.splitlines():
        line = raw_line.replace("**", "").strip()
        if not line:
            y += 10
            continue
        is_h1 = line.startswith("# ")
        is_h2 = line.startswith("## ")
        font_size = 15 if is_h1 else (12 if is_h2 else 10)
        clean_line = line.lstrip("# ").strip()

        wrapped_rect = pymupdf.Rect(margin, y, 595 - margin, max_y)
        rc = page.insert_textbox(
            wrapped_rect,
            clean_line,
            fontsize=font_size,
            fontname="helv",
        )
        if rc < 0:
            page = doc.new_page(width=595, height=842)
            y = margin
            wrapped_rect = pymupdf.Rect(margin, y, 595 - margin, max_y)
            page.insert_textbox(
                wrapped_rect,
                clean_line,
                fontsize=font_size,
                fontname="helv",
            )
        line_count = max(1, (len(clean_line) // 85) + 1)
        y += line_count * (font_size + 5) + (6 if (is_h1 or is_h2) else 2)
        if y > max_y - 30:
            page = doc.new_page(width=595, height=842)
            y = margin

    doc.save(pdf_path)
    doc.close()
    return pdf_path
