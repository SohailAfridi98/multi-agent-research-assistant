"""Professional dark-theme Gradio SaaS dashboard for Multi-Agent Research Assistant."""

import tempfile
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
:root {
    --bg-main: #0B1020;
    --bg-card: #141C30;
    --bg-secondary: #1B2740;
    --border-color: #293650;
    --accent: #F97316;
    --success: #22C55E;
    --error: #EF4444;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
}
body, .gradio-container {
    background: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.hero-banner {
    background: linear-gradient(135deg, #141C30 0%, #1B2740 100%);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin: 0 0 4px 0;
}
.hero-sub {
    color: var(--text-secondary) !important;
    font-size: 0.92rem;
    margin: 0;
}
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 12px;
}
.agent-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 12px 14px;
    transition: border-color 0.2s ease;
}
.agent-card.running {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(249, 115, 22, 0.35);
}
.agent-card.completed { border-color: var(--success); }
.agent-card.failed { border-color: var(--error); }
.agent-name {
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--text-primary) !important;
    margin-bottom: 6px;
}
.status-badge {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--bg-secondary);
    color: var(--text-secondary);
}
.agent-card.running .status-badge {
    background: rgba(249, 115, 22, 0.18);
    color: #FDBA74;
}
.agent-card.completed .status-badge {
    background: rgba(34, 197, 94, 0.18);
    color: #86EFAC;
}
.agent-card.failed .status-badge {
    background: rgba(239, 68, 68, 0.18);
    color: #FCA5A5;
}
.workflow-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 0.82rem;
}
.wf-node {
    padding: 4px 10px;
    border-radius: 8px;
    background: var(--bg-secondary);
    border: 1px solid var(--border-color);
    color: var(--text-secondary);
    font-weight: 600;
}
.wf-node.running { border-color: var(--accent); color: #FDBA74; }
.wf-node.completed { border-color: var(--success); color: #86EFAC; }
.wf-node.failed { border-color: var(--error); color: #FCA5A5; }
.wf-arrow { color: var(--text-secondary); font-weight: 700; }
.wf-loop {
    margin-left: auto;
    color: var(--text-secondary);
    font-size: 0.78rem;
}
.panel-box {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 14px !important;
}
.panel-box .block,
.panel-box .form,
.panel-box textarea,
.panel-box input,
.panel-box .wrap {
    background: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-color) !important;
}
.panel-box label span,
.panel-box .prose,
.panel-box .prose *,
.panel-box .markdown-text,
.panel-box .markdown-text *,
.panel-box button[role="tab"] {
    color: var(--text-primary) !important;
}
.panel-box .prose a { color: #38BDF8 !important; }
.char-counter {
    color: var(--text-secondary) !important;
    font-size: 0.80rem !important;
    text-align: right;
    margin-top: -6px;
}
button.primary {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
@media (max-width: 1024px) {
    .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
    .pipeline-grid { grid-template-columns: 1fr; }
    .wf-loop { margin-left: 0; width: 100%; }
}

.status-badge, .wf-node, .wf-arrow, .wf-loop {
    color: #CBD5E1 !important;
}
.panel-box .label-wrap,
.panel-box .label-wrap span,
.panel-box .label-wrap svg {
    color: #F8FAFC !important;
    fill: #F8FAFC !important;
}
.panel-box fieldset label,
.panel-box .wrap > label {
    background: #1B2740 !important;
    border: 1px solid #293650 !important;
    color: #F8FAFC !important;
}
.panel-box fieldset label.selected,
.panel-box .wrap > label.selected {
    border-color: #F97316 !important;
    background: rgba(249, 115, 22, 0.18) !important;
}
.panel-box textarea::placeholder {
    color: #94A3B8 !important;
}
.panel-box .gallery button,
.panel-box table.samples td {
    background: #1B2740 !important;
    color: #F8FAFC !important;
    border-color: #293650 !important;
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
        state_cls, detail = statuses.get(key, ("ready", "Ready"))
        cards.append(
            f'<div class="agent-card {state_cls}">'
            f'<div class="agent-name">{label}</div>'
            f'<span class="status-badge">{detail}</span>'
            f"</div>"
        )
    return f'<div class="pipeline-grid">{"".join(cards)}</div>'


def _render_workflow_html(
    statuses: dict[str, tuple[str, str]],
    loop_count: int = 0,
    max_loops: int = 2,
) -> str:
    p_cls = statuses.get("planner", ("ready", ""))[0]
    r_cls = statuses.get("researcher", ("ready", ""))[0]
    e_cls = "completed" if r_cls == "completed" else r_cls
    v_cls = statuses.get("verifier", ("ready", ""))[0]
    w_cls = statuses.get("writer", ("ready", ""))[0]
    return (
        '<div class="workflow-bar">'
        f'<span class="wf-node {p_cls}">Planner</span><span class="wf-arrow">&rarr;</span>'
        f'<span class="wf-node {r_cls}">Researcher</span><span class="wf-arrow">&rarr;</span>'
        f'<span class="wf-node {e_cls}">Evidence</span><span class="wf-arrow">&rarr;</span>'
        f'<span class="wf-node {v_cls}">Verifier</span><span class="wf-arrow">&rarr;</span>'
        f'<span class="wf-node {w_cls}">Report Writer</span>'
        f'<span class="wf-loop">Conditional Loop: {loop_count}/{max_loops}</span>'
        "</div>"
    )


def _toggle_pdf_visibility(mode: str) -> Any:
    return gr.update(visible=(mode != "Web"))


def _count_chars(text: str) -> str:
    return f"{len(text or '')} characters"


def _write_report_file(markdown_text: str) -> str | None:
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
        "### Agent Activity & Security",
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
    """Run the research workflow synchronously and return (activity, report, citations)."""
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
) -> Iterator[tuple[str, str, str, str, str, str, Any]]:
    """Stream live agent status, workflow state, report, and export path."""
    max_l = int(max_loops)
    statuses: dict[str, tuple[str, str]] = {
        "planner": ("waiting", "Waiting"),
        "researcher": ("waiting", "Waiting"),
        "verifier": ("waiting", "Waiting"),
        "writer": ("waiting", "Waiting"),
    }

    if not query or not query.strip():
        msg = "Please enter a research question."
        yield (
            _render_pipeline_html(statuses),
            _render_workflow_html(statuses, 0, max_l),
            msg,
            msg,
            "",
            "",
            None,
        )
        return

    try:
        if mode in ("PDF", "Hybrid (Web + PDF)"):
            statuses["researcher"] = ("running", "Running · Indexing PDFs")
            yield (
                _render_pipeline_html(statuses),
                _render_workflow_html(statuses, 0, max_l),
                "### Preparing PDF Index\nExtracting pages and building FAISS + BM25 index.",
                "Indexing uploaded PDF(s)...",
                "",
                "",
                None,
            )

        active_search, err = _resolve_search_fn(mode, pdf_files, search_fn=None)
        if err or active_search is None:
            statuses["researcher"] = ("failed", "Failed · Missing PDF")
            yield (
                _render_pipeline_html(statuses),
                _render_workflow_html(statuses, 0, max_l),
                err or "Setup error.",
                err or "",
                "",
                "",
                None,
            )
            return

        statuses["planner"] = ("running", "Running")
        statuses["researcher"] = ("waiting", "Waiting")
        yield (
            _render_pipeline_html(statuses),
            _render_workflow_html(statuses, 0, max_l),
            "### Running Planner Agent...",
            "Decomposing research question...",
            "",
            "",
            None,
        )

        app = build_workflow(search_fn=active_search)
        state: dict[str, Any] = dict(create_initial_state(query=query, max_loops=max_l))

        for update in app.stream(state):
            for node_name, node_output in update.items():
                if isinstance(node_output, dict):
                    state.update(node_output)
                if state.get("error"):
                    statuses[node_name] = ("failed", "Failed")
                elif node_name == "planner":
                    statuses["planner"] = ("completed", "Completed")
                    statuses["researcher"] = ("running", "Running")
                elif node_name == "researcher":
                    loop_num = state.get("loop_count", 1)
                    statuses["researcher"] = ("completed", f"Completed · Loop {loop_num}")
                    statuses["verifier"] = ("running", "Running")
                elif node_name == "verifier":
                    ver = state.get("verification")
                    if ver and ver.is_sufficient:
                        statuses["verifier"] = ("completed", f"Completed · {ver.confidence:.0%}")
                        statuses["writer"] = ("running", "Running")
                    elif state.get("loop_count", 0) < max_l:
                        statuses["verifier"] = ("completed", "Completed · Needs more data")
                        statuses["researcher"] = ("running", "Running · Retry")
                    else:
                        statuses["verifier"] = ("completed", "Completed · Max loops")
                        statuses["writer"] = ("running", "Running")
                elif node_name == "writer":
                    statuses["writer"] = ("completed", "Completed")

                report = state.get("report")
                report_md = (
                    format_report_markdown(report)
                    if report is not None
                    else f"Executing `{node_name}`..."
                )
                export_path = _write_report_file(report_md) if report is not None else None
                yield (
                    _render_pipeline_html(statuses),
                    _render_workflow_html(statuses, state.get("loop_count", 0), max_l),
                    _format_activity(state),
                    report_md,
                    _format_citations(state),
                    report_md if report is not None else "",
                    export_path,
                )
    except Exception as exc:
        error_text = f"### Execution Error\n`{type(exc).__name__}: {exc}`"
        statuses["writer"] = ("failed", "Failed")
        yield (
            _render_pipeline_html(statuses),
            _render_workflow_html(statuses, 0, max_l),
            error_text,
            error_text,
            "",
            "",
            None,
        )


def build_gradio_app() -> gr.Blocks:
    """Create the upgraded dark-theme Gradio SaaS dashboard."""
    initial_statuses = {
        "planner": ("ready", "Ready"),
        "researcher": ("ready", "Ready"),
        "verifier": ("ready", "Ready"),
        "writer": ("ready", "Ready"),
    }

    with gr.Blocks(title="Multi-Agent Research Assistant") as demo:
        gr.HTML(DASHBOARD_CSS)
        gr.HTML(
            '<div class="hero-banner">'
            '<div class="hero-title">Multi-Agent Research Assistant</div>'
            '<div class="hero-sub">LangGraph Orchestration · Gemini Structured Outputs · '
            "Tavily Web Search · Hybrid FAISS + BM25 PDF Retrieval</div>"
            "</div>"
        )

        pipeline_status = gr.HTML(value=_render_pipeline_html(initial_statuses))
        workflow_status = gr.HTML(value=_render_workflow_html(initial_statuses, 0, 2))

        with gr.Row():
            with gr.Column(scale=4, elem_classes=["panel-box"]):
                query_input = gr.Textbox(
                    label="Research Question",
                    placeholder="Ask a complex question or query uploaded research PDFs...",
                    lines=4,
                )
                char_count = gr.Markdown(value="0 characters", elem_classes=["char-counter"])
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
                    visible=False,
                )
                with gr.Accordion("Advanced Settings", open=False):
                    loops_input = gr.Slider(
                        minimum=1,
                        maximum=4,
                        value=2,
                        step=1,
                        label="Max Research Loops",
                    )
                with gr.Row():
                    run_btn = gr.Button("Run Research", variant="primary", scale=3)
                    stop_btn = gr.Button("Stop Research", variant="stop", scale=1)

                gr.Examples(
                    examples=[
                        ["What are the latest defenses against prompt injection in Agentic AI?"],
                        ["Compare FAISS and BM25 for hybrid RAG retrieval."],
                        ["How does LangGraph handle conditional routing in multi-agent systems?"],
                    ],
                    inputs=[query_input],
                )

            with gr.Column(scale=8, elem_classes=["panel-box"]):
                with gr.Tabs():
                    with gr.Tab("Final Research Report"):
                        report_output = gr.Markdown(
                            value="*Your cited research report will appear here.*"
                        )
                    with gr.Tab("Agent Activity & Security"):
                        activity_output = gr.Markdown(
                            value="*Live subtasks, loop counts, and prompt-injection checks.*"
                        )
                    with gr.Tab("Source Citations"):
                        citations_output = gr.Markdown(
                            value="*Verified URLs and PDF page references.*"
                        )

                with gr.Accordion("Export & Copy Report", open=False):
                    download_btn = gr.DownloadButton(label="Download Report (.md)")
                    raw_markdown = gr.Code(
                        label="Copy Markdown",
                        language="markdown",
                        lines=8,
                    )

        query_input.change(fn=_count_chars, inputs=[query_input], outputs=[char_count])
        mode_input.change(fn=_toggle_pdf_visibility, inputs=[mode_input], outputs=[pdf_input])

        run_event = run_btn.click(
            fn=stream_research_query,
            inputs=[query_input, mode_input, pdf_input, loops_input],
            outputs=[
                pipeline_status,
                workflow_status,
                activity_output,
                report_output,
                citations_output,
                raw_markdown,
                download_btn,
            ],
        )
        run_event.then(fn=lambda: "", inputs=None, outputs=[query_input])
        stop_btn.click(fn=None, inputs=None, outputs=None, cancels=[run_event])

    return demo


if __name__ == "__main__":
    build_gradio_app().launch(inbrowser=True)
