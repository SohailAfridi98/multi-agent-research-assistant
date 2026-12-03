"""Modern dark-theme Gradio dashboard for the Multi-Agent Research Assistant."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr

from research_assistant.agents.researcher import SearchFn, deduplicate_evidence
from research_assistant.agents.writer import format_report_markdown
from research_assistant.graph.state import create_initial_state
from research_assistant.graph.workflow import build_workflow, run_research_workflow
from research_assistant.schemas.evidence import SourceEvidence
from research_assistant.tools.pdf_reader import DocumentChunk, load_and_chunk_pdf
from research_assistant.tools.retrieval import HybridRetriever
from research_assistant.tools.web_search import make_tavily_search_fn

DASHBOARD_CSS = """
<style>
body, .gradio-container {
    background: #0b1020 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.hero-banner {
    background: linear-gradient(135deg, #111936 0%, #172554 55%, #0f172a 100%);
    border: 1px solid #293860;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 6px 0;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.94rem;
    margin: 0;
}
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
}
.agent-card {
    background: #11182d;
    border: 1px solid #253252;
    border-radius: 12px;
    padding: 12px 14px;
}
.agent-card.active {
    border-color: #38bdf8;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
}
.agent-card.done {
    border-color: #22c55e;
}
.agent-card.error {
    border-color: #ef4444;
}
.agent-name {
    font-weight: 700;
    font-size: 0.92rem;
    color: #f8fafc;
    margin-bottom: 4px;
}
.agent-status {
    font-size: 0.80rem;
    color: #94a3b8;
}
.agent-card.active .agent-status { color: #38bdf8; font-weight: 600; }
.agent-card.done .agent-status { color: #4ade80; font-weight: 600; }
.agent-card.error .agent-status { color: #f87171; font-weight: 600; }
.panel-box {
    background: #11182d !important;
    border: 1px solid #253252 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #f8fafc !important;
    margin: 0 0 6px 0;
}
.hero-sub {
    color: #cbd5e1 !important;
    font-size: 0.94rem;
    margin: 0;
}
.agent-name {
    font-weight: 700;
    font-size: 0.92rem;
    color: #f8fafc !important;
    margin-bottom: 4px;
}
.panel-box .prose,
.panel-box .prose *,
.panel-box .markdown-text,
.panel-box .markdown-text *,
.panel-box button[role="tab"] {
    color: #e2e8f0 !important;
}
.panel-box .prose a {
    color: #38bdf8 !important;
}

</style>
"""


def _render_pipeline_html(statuses: dict[str, tuple[str, str]]) -> str:
    agents = [
        ("planner", "1. Planner Agent"),
        ("researcher", "2. Research Agent"),
        ("verifier", "3. Verification Agent"),
        ("writer", "4. Report Writer"),
    ]
    cards: list[str] = []
    for key, label in agents:
        state_cls, detail = statuses.get(key, ("idle", "Waiting"))
        cards.append(
            f'<div class="agent-card {state_cls}">'
            f'<div class="agent-name">{label}</div>'
            f'<div class="agent-status">{detail}</div>'
            f"</div>"
        )
    return f'<div class="pipeline-grid">{"".join(cards)}</div>'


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


def _resolve_search_fn(
    mode: str,
    pdf_files: list[Any] | None,
    search_fn: SearchFn | None,
) -> tuple[SearchFn | None, str | None]:
    if search_fn is not None:
        return search_fn, None
    pdf_paths = _extract_pdf_paths(pdf_files)
    if mode == "PDF":
        if not pdf_paths:
            return None, "Please upload at least one PDF for PDF mode."
        return _build_pdf_search_fn(pdf_paths), None
    if mode == "Hybrid (Web + PDF)":
        web_fn = make_tavily_search_fn()
        if pdf_paths:
            pdf_fn = _build_pdf_search_fn(pdf_paths)

            def _hybrid_search(q: str) -> list[SourceEvidence]:
                return deduplicate_evidence([*web_fn(q), *pdf_fn(q)])

            return _hybrid_search, None
        return web_fn, None
    return make_tavily_search_fn(), None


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

    active_search, err = _resolve_search_fn(mode, pdf_files, search_fn)
    if err or active_search is None:
        return err or "Failed to initialize search.", "", ""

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


def stream_research_query(
    query: str,
    mode: str = "Web",
    pdf_files: list[Any] | None = None,
    max_loops: int = 2,
) -> Iterator[tuple[str, str, str, str]]:
    """Stream live pipeline status and outputs to the Gradio UI."""
    statuses: dict[str, tuple[str, str]] = {
        "planner": ("idle", "Waiting"),
        "researcher": ("idle", "Waiting"),
        "verifier": ("idle", "Waiting"),
        "writer": ("idle", "Waiting"),
    }

    if not query or not query.strip():
        msg = "Please enter a research question."
        yield _render_pipeline_html(statuses), msg, msg, ""
        return

    try:
        if mode in ("PDF", "Hybrid (Web + PDF)"):
            statuses["researcher"] = ("active", "Indexing PDFs (first run loads model)...")
            yield (
                _render_pipeline_html(statuses),
                "### Preparing PDF Index...\nExtracting pages and computing embeddings.",
                "Indexing uploaded PDF(s)...",
                "",
            )

        active_search, err = _resolve_search_fn(mode, pdf_files, search_fn=None)
        if err or active_search is None:
            statuses["researcher"] = ("error", "Missing PDF")
            yield _render_pipeline_html(statuses), err or "Setup error.", err or "", ""
            return

        statuses["planner"] = ("active", "Decomposing query...")
        statuses["researcher"] = ("idle", "Waiting")
        yield (
            _render_pipeline_html(statuses),
            "### Running Planner Agent...",
            "Planning research subtasks...",
            "",
        )

        app = build_workflow(search_fn=active_search)
        state: dict[str, Any] = dict(create_initial_state(query=query, max_loops=int(max_loops)))

        for update in app.stream(state):
            for node_name, node_output in update.items():
                if isinstance(node_output, dict):
                    state.update(node_output)
                if state.get("error"):
                    statuses[node_name] = ("error", "Failed")
                elif node_name == "planner":
                    statuses["planner"] = ("done", "Plan ready")
                    statuses["researcher"] = ("active", "Collecting evidence...")
                elif node_name == "researcher":
                    statuses["researcher"] = ("done", f"Loop {state.get('loop_count', 1)} done")
                    statuses["verifier"] = ("active", "Auditing evidence...")
                elif node_name == "verifier":
                    ver = state.get("verification")
                    ver_label = (
                        f"Sufficient ({ver.confidence:.0%})"
                        if ver and ver.is_sufficient
                        else "Checking coverage"
                    )
                    statuses["verifier"] = ("done", ver_label)
                    statuses["writer"] = ("active", "Drafting report...")
                elif node_name == "writer":
                    statuses["writer"] = ("done", "Report complete")

                report = state.get("report")
                report_md = (
                    format_report_markdown(report)
                    if report is not None
                    else f"Running `{node_name}`..."
                )
                yield (
                    _render_pipeline_html(statuses),
                    _format_activity(state),
                    report_md,
                    _format_citations(state),
                )
    except Exception as exc:
        error_text = f"### Execution Error\n`{type(exc).__name__}: {exc}`"
        statuses["writer"] = ("error", "Failed")
        yield _render_pipeline_html(statuses), error_text, error_text, ""


def build_gradio_app() -> gr.Blocks:
    """Create the upgraded dark-theme Gradio Blocks dashboard."""
    initial_pipeline = _render_pipeline_html(
        {
            "planner": ("idle", "Ready"),
            "researcher": ("idle", "Ready"),
            "verifier": ("idle", "Ready"),
            "writer": ("idle", "Ready"),
        }
    )

    with gr.Blocks(title="Multi-Agent Research Assistant") as demo:
        gr.HTML(DASHBOARD_CSS)
        gr.HTML(
            '<div class="hero-banner">'
            '<div class="hero-title">Multi-Agent Research Assistant</div>'
            '<div class="hero-sub">LangGraph Orchestration · Gemini Structured Outputs · '
            "Tavily Web Search · Hybrid FAISS + BM25 PDF Retrieval</div>"
            "</div>"
        )

        pipeline_status = gr.HTML(value=initial_pipeline)

        with gr.Row():
            with gr.Column(scale=4, elem_classes=["panel-box"]):
                query_input = gr.Textbox(
                    label="Research Question",
                    placeholder="Ask a complex question or query an uploaded paper...",
                    lines=4,
                )
                mode_input = gr.Radio(
                    choices=["Web", "PDF", "Hybrid (Web + PDF)"],
                    value="Web",
                    label="Research Mode",
                )
                pdf_input = gr.File(
                    label="Upload PDF Papers (PDF / Hybrid Mode)",
                    file_count="multiple",
                    file_types=[".pdf"],
                    height=125,
                )
                loops_input = gr.Slider(
                    minimum=1,
                    maximum=4,
                    value=2,
                    step=1,
                    label="Max Research Loops",
                )
                run_btn = gr.Button("Run Multi-Agent Research", variant="primary")
                gr.Examples(
                    examples=[
                        ["What are the latest defenses against prompt injection in Agentic AI?"],
                        ["Compare FAISS and BM25 for hybrid RAG retrieval."],
                    ],
                    inputs=[query_input],
                )

            with gr.Column(scale=8, elem_classes=["panel-box"]):
                with gr.Tabs():
                    with gr.Tab("Final Report"):
                        report_output = gr.Markdown(
                            value="*Your cited research report will appear here.*"
                        )
                    with gr.Tab("Agent Activity & Security"):
                        activity_output = gr.Markdown(
                            value="*Live agent subtasks, loop counts, and security flags.*"
                        )
                    with gr.Tab("Source Citations"):
                        citations_output = gr.Markdown(
                            value="*Verified URLs and PDF page references.*"
                        )

        run_btn.click(
            fn=stream_research_query,
            inputs=[query_input, mode_input, pdf_input, loops_input],
            outputs=[pipeline_status, activity_output, report_output, citations_output],
        ).then(
            fn=lambda: "",
            inputs=None,
            outputs=[query_input],
        )

    return demo


if __name__ == "__main__":
    build_gradio_app().launch(inbrowser=True)
