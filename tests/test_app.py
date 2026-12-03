from pathlib import Path
from typing import Any

import gradio as gr

from research_assistant.agents.researcher import _SynthesizedClaims
from research_assistant.app import (
    _count_chars,
    _on_mode_change,
    _render_pipeline_html,
    _render_workflow_html,
    _toggle_pdf_visibility,
    _write_report_file,
    build_gradio_app,
    execute_research_query,
)
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import (
    Citation,
    FinalReport,
    ResearchFindings,
    ResearchPlan,
    ResearchTask,
)
from research_assistant.ui_helpers import (
    format_execution_timeline,
    format_interactive_citations,
    format_reader_markdown,
    render_stats_html,
    write_report_pdf_file,
)


class FakeStructured:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def invoke(self, messages: list[Any]) -> Any:
        return self._payload


class FakeAppLLM:
    def with_structured_output(self, schema: Any) -> FakeStructured:
        if schema is ResearchPlan:
            return FakeStructured(
                ResearchPlan(
                    original_query="Agentic AI security",
                    subtasks=[
                        ResearchTask(
                            task_id="T1",
                            question="What is prompt injection?",
                            search_queries=["prompt injection"],
                        )
                    ],
                )
            )
        if schema is _SynthesizedClaims:
            return FakeStructured(
                _SynthesizedClaims(
                    summary="Prompt injection is a core risk.",
                    key_claims=[
                        Claim(
                            statement="Prompt injection is a core risk.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                )
            )
        if schema is VerificationResult:
            return FakeStructured(
                VerificationResult(
                    is_sufficient=True,
                    confidence=0.95,
                    verified_claims=[
                        Claim(
                            statement="Prompt injection is a core risk.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                )
            )
        if schema is FinalReport:
            return FakeStructured(
                FinalReport(
                    title="Agentic AI Security",
                    executive_summary="Prompt injection is a core risk [1].",
                    sections=["## Overview\nDetails [1]."],
                    citations=[
                        Citation(index=1, title="OWASP LLM", url="https://owasp.org/llm")
                    ],
                )
            )
        raise ValueError(f"Unexpected schema: {schema}")


def test_execute_research_query_rejects_blank_input() -> None:
    activity, report, citations = execute_research_query("   ")
    assert "Please enter a research question" in activity
    assert report == ""
    assert citations == ""


def test_execute_research_query_requires_pdf_in_pdf_mode() -> None:
    activity, _, _ = execute_research_query("Summarize paper", mode="PDF", pdf_files=None)
    assert "upload at least one PDF" in activity


def test_execute_research_query_formats_outputs() -> None:
    def fake_search(_: str) -> list[SourceEvidence]:
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet="Prompt injection is a top risk.",
            )
        ]

    activity, report, citations = execute_research_query(
        query="Agentic AI security",
        mode="Web",
        search_fn=fake_search,
        llm=FakeAppLLM(),
    )

    assert "Agent Activity" in activity
    assert "sufficient=`True`" in activity
    assert "# Agentic AI Security" in report
    assert "[OWASP LLM](https://owasp.org/llm)" in citations


def test_build_gradio_app_returns_blocks() -> None:
    app = build_gradio_app()
    assert isinstance(app, gr.Blocks)


def test_ui_helpers_and_phase2_features() -> None:
    assert _count_chars("hello") == "5 characters"
    assert _toggle_pdf_visibility("Web")["visible"] is False
    assert _toggle_pdf_visibility("PDF")["visible"] is True

    vis_update, hero_html = _on_mode_change("PDF")
    assert vis_update["visible"] is True
    assert "Mode: PDF" in hero_html

    statuses = {
        "planner": ("completed", "Completed"),
        "researcher": ("running", "Running"),
        "verifier": ("waiting", "Waiting"),
        "writer": ("failed", "Failed"),
    }
    assert "Completed" in _render_pipeline_html(statuses)
    assert "Conditional Loop: 1/2" in _render_workflow_html(statuses, 1, 2)

    state = {
        "loop_count": 1,
        "findings": ResearchFindings(
            evidence=[
                SourceEvidence(
                    url="https://owasp.org/llm",
                    title="OWASP LLM",
                    snippet="Prompt injection is a major risk.",
                    published_date="2026-01-15",
                ),
                SourceEvidence(
                    url="pdf://paper.pdf#page=2",
                    title="paper.pdf (page 2)",
                    snippet="Unverified background snippet.",
                ),
            ]
        ),
        "verification": VerificationResult(
            is_sufficient=True,
            confidence=0.9,
            verified_claims=[
                Claim(
                    statement="Prompt injection is a major risk.",
                    source_urls=["https://owasp.org/llm"],
                    supported=True,
                )
            ],
        ),
        "report": FinalReport(
            title="Security Report",
            executive_summary="Summary [1].",
            sections=["## Threats\nPrompt injection [1]."],
            citations=[Citation(index=1, title="OWASP LLM", url="https://owasp.org/llm")],
        ),
    }

    stats_html = render_stats_html(state, duration_seconds=4.2, report_markdown="Sample text")
    assert "4.2s" in stats_html
    assert "Sources Discovered" in stats_html

    reader_md = format_reader_markdown(state["report"])
    assert "Table of Contents" in reader_md
    assert "[[1]](https://owasp.org/llm)" in reader_md

    citations_md = format_interactive_citations(state)
    assert "Verified (supports verified claim)" in citations_md
    assert "Retrieved (unverified)" in citations_md
    assert "2026-01-15" in citations_md

    timeline_md = format_execution_timeline(
        [
            {
                "agent": "Planner Agent",
                "status": "Completed",
                "duration_s": 1.2,
                "tool": "Gemini",
                "input_summary": "Query",
                "output_summary": "2 subtasks",
            }
        ],
        state,
    )
    assert "Planner Agent" in timeline_md
    assert "90%" in timeline_md

    md_path = _write_report_file("# Sample Report")
    pdf_path = write_report_pdf_file("# Sample Report\n\n## Summary\nBody text.")
    assert md_path is not None and Path(md_path).exists()
    assert pdf_path is not None and Path(pdf_path).exists()
