# Multi-Agent Research Assistant

[[https://github.com/SohailAfridi98/multi-agent-research-assistant/actions/workflows/ci.yml/badge.svg]](https://github.com/SohailAfridi98/multi-agent-research-assistant/actions/workflows/ci.yml)

A modular multi-agent AI research system built with **LangGraph**, **Gemini**, **Tavily**, and **Hybrid PDF Retrieval (PyMuPDF + FAISS + BM25)**. Specialized agents collaborate to plan subtasks, collect evidence, verify claims against raw sources, and generate cited reports.

## Architecture

```mermaid
flowchart TD
    A["User Query"] --> B["Planner Agent"]
    B --> C["Research Agent (Web / PDF)"]
    C --> D["Verification Agent (Grounding + Security)"]
    D -- "Insufficient & loops < max" --> C
    D -- "Sufficient or max loops reached" --> E["Report Writer Agent"]
    E --> F["Cited Research Report"]
```

## Key Features
- **LangGraph Orchestration**: Shared `ResearchState`, targeted retry queries for missing topics, and a hard `max_loops` cap.
- **Independent Verification**: Audits raw evidence snippets directly, demotes claims without valid retrieved URLs, and flags contradictions.
- **Prompt-Injection Defenses**: Sanitizes boundary tags and scans untrusted web/PDF content for instruction-override or exfiltration patterns.
- **Web + PDF Research Modes**: Live web search via Tavily and local PDF research using PyMuPDF + `BAAI/bge-small-en-v1.5` + FAISS + BM25.
- **Gradio UI & Offline CI**: Interactive web app (`src/research_assistant/app.py`) and 44 offline `pytest` unit tests + `ruff` checks in GitHub Actions.

## Quickstart

```bash
git clone https://github.com/SohailAfridi98/multi-agent-research-assistant.git
cd multi-agent-research-assistant
python -m venv .venv
source .venv/Scripts/activate
pip install -e ".[dev]"
cp .env.example .env
```

### Launch the Gradio App
```bash
python -m research_assistant.app
```

### Run Offline Tests & Linter
```bash
ruff check .
pytest -v
```

### Run Evaluation Benchmark
Use `evaluate_dataset` in `src/research_assistant/evaluation/evaluator.py` to compare `single_agent`, `multi_agent_no_verification`, and `multi_agent_with_verification` on your own `EvalSample` dataset.

See [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for architecture and security details.
