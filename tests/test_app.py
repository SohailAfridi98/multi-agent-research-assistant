from typing import Any

import gradio as gr

from research_assistant.agents.researcher import _SynthesizedClaims
from research_assistant.app import (
    _count_chars,
    _render_pipeline_html,
    _render_workflow_html,
    _toggle_pdf_visibility,
    _write_report_file,
    build_gradio_app,
    execute_research_query,
)
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import Citation, FinalReport, ResearchPlan, ResearchTask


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


def test_ui_helpers_states_and_visibility() -> None:
    assert _count_chars("hello") == "5 characters"
    assert _toggle_pdf_visibility("Web")["visible"] is False
    assert _toggle_pdf_visibility("PDF")["visible"] is True

    statuses = {
        "planner": ("completed", "Completed"),
        "researcher": ("running", "Running"),
        "verifier": ("waiting", "Waiting"),
        "writer": ("failed", "Failed"),
    }
    pipeline_html = _render_pipeline_html(statuses)
    workflow_html = _render_workflow_html(statuses, loop_count=1, max_loops=2)

    assert "Completed" in pipeline_html
    assert "Running" in pipeline_html
    assert "Conditional Loop: 1/2" in workflow_html

    path = _write_report_file("# Sample Report")
    assert path is not None and path.endswith(".md")
