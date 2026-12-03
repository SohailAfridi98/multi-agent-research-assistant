"""Gradio web interface for the Multi-Agent Research Assistant."""

from pathlib import Path
from typing import Any

import gradio as gr

from research_assistant.agents.researcher import SearchFn, deduplicate_evidence
from research_assistant.agents.writer import format_report_markdown
from research_assistant.graph.workflow import run_research_workflow
from research_assistant.schemas.evidence import SourceEvidence
from research_assistant.tools.pdf_reader import DocumentChunk, load_and_chunk_pdf
from research_assistant.tools.retrieval import HybridRetriever
from research_assistant.tools.web_search import make_tavily_search_fn


def _extract_pdf_paths(pdf_files: list[Any] | None) -> list[Path]:
    if not pdf_files:
        return []
    paths: list[Path] = []
    for item in pdf_files:
        raw = getattr(item, "name", item)
        if raw:
            paths.append(Path(str(raw)))
    return paths


def _build_pdf_search_fn(pdf_paths: list[Path]) -> SearchFn:
    all_chunks: list[DocumentChunk] = []
    for path in pdf_paths:
        all_chunks.extend(load_and_chunk_pdf(path))
    retriever = HybridRetriever(chunks=all_chunks)
    return retriever.as_search_fn(top_k=5)


def _format_activity(state: dict[str, Any]) -> str:
    plan = state.get("plan")
    findings = state.get("findings")
    verification = state.get("verification")
    lines = [
        "### Agent Activity",
        f"- **Research Loops Completed**: {state.get('loop_count', 0)}",
    ]
    if plan is not None:
        lines.append(f"- **Planner Subtasks**: {len(plan.subtasks)}")
        for task in plan.subtasks:
            lines.append(f"  - `{task.task_id}`: {task.question}")
    if findings is not None:
        lines.append(f"- **Evidence Collected**: {len(findings.evidence)} unique sources")
    if verification is not None:
        lines.append(
            f"- **Verifier**: sufficient=`{verification.is_sufficient}`, "
            f"confidence=`{verification.confidence:.2f}`"
        )
        if verification.security_flags:
            lines.append(f"- **Security Flags**: {len(verification.security_flags)}")
            for flag in verification.security_flags:
                lines.append(f"  - {flag}")
    if state.get("error"):
        lines.append(f"- **Error**: {state['error']}")
    return "\n".join(lines)


def _format_citations(state: dict[str, Any]) -> str:
    report = state.get("report")
    if report is None or not report.citations:
        return "No citations available."
    return "\n".join(f"{c.index}. [{c.title}]({c.url})" for c in report.citations)


def execute_research_query(
    query: str,
    mode: str = "Web",
    pdf_files: list[Any] | None = None,
    max_loops: int = 2,
    search_fn: SearchFn | None = None,
    llm: Any | None = None,
) -> tuple[str, str, str]:
    """Run the research workflow and format (activity, report, citations) Markdown."""
    if not query or not query.strip():
        return "Please enter a research question.", "", ""

    active_search = search_fn
    if active_search is None:
        pdf_paths = _extract_pdf_paths(pdf_files)
        if mode == "PDF":
            if not pdf_paths:
                return "Please upload at least one PDF for PDF mode.", "", ""
            active_search = _build_pdf_search_fn(pdf_paths)
        elif mode == "Hybrid (Web + PDF)":
            web_fn = make_tavily_search_fn()
            if pdf_paths:
                pdf_fn = _build_pdf_search_fn(pdf_paths)

                def _hybrid_search(q: str) -> list[SourceEvidence]:
                    return deduplicate_evidence([*web_fn(q), *pdf_fn(q)])

                active_search = _hybrid_search
            else:
                active_search = web_fn
        else:
            active_search = make_tavily_search_fn()

    state = run_research_workflow(
        query=query,
        search_fn=active_search,
        llm=llm,
        max_loops=max_loops,
    )

    activity_md = _format_activity(state)
    report = state.get("report")
    report_md = format_report_markdown(report) if report is not None else "No report generated."
    citations_md = _format_citations(state)
    return activity_md, report_md, citations_md


def build_gradio_app() -> gr.Blocks:
    """Create the Gradio Blocks application."""
    with gr.Blocks(title="Multi-Agent Research Assistant") as demo:
        gr.Markdown("# Multi-Agent Research Assistant")
        gr.Markdown(
            "Ask a research question. Specialized **Planner**, **Research**, "
            "**Verification**, and **Report Writer** agents collaborate via LangGraph."
        )

        with gr.Row():
            query_input = gr.Textbox(
                label="Research Question",
                placeholder="e.g., What are the latest developments in Agentic AI security?",
                lines=2,
                scale=3,
            )
            mode_input = gr.Radio(
                choices=["Web", "PDF", "Hybrid (Web + PDF)"],
                value="Web",
                label="Research Mode",
                scale=1,
            )

        with gr.Row():
            pdf_input = gr.File(
                label="Upload PDF Papers (for PDF / Hybrid mode)",
                file_count="multiple",
                file_types=[".pdf"],
            )
            loops_input = gr.Slider(
                minimum=1,
                maximum=4,
                value=2,
                step=1,
                label="Max Research Loops",
            )

        run_btn = gr.Button("Run Research", variant="primary")

        with gr.Tabs():
            with gr.Tab("Final Report"):
                report_output = gr.Markdown()
            with gr.Tab("Agent Activity"):
                activity_output = gr.Markdown()
            with gr.Tab("Source Citations"):
                citations_output = gr.Markdown()

        run_btn.click(
            fn=execute_research_query,
            inputs=[query_input, mode_input, pdf_input, loops_input],
            outputs=[activity_output, report_output, citations_output],
        )

    return demo


if __name__ == "__main__":
    build_gradio_app().launch()
