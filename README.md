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

### Live Benchmark Results (5 Queries, `gemini-3.5-flash-lite` + Tavily)

Measured via `python scripts/run_benchmark.py` (raw JSON saved in `docs/benchmark_results.json`):

| Configuration | Task Completion | Citation Accuracy | Evidence Coverage | Factual Support | Avg Latency (s) | Avg Est. Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_agent` | 100% | 100% | 93% | 100% | 7.22 | 621 |
| `multi_agent_no_verification` | 100% | 100% | 93% | 100% | 18.68 | 839 |
| `multi_agent_with_verification` | 100% | 100% | 93% | 100% | 23.37 | 952 |

**Takeaway:** Zero-fabrication citation filtering keeps citation accuracy at 100% across all modes. Adding multi-agent planning and independent verification increases latency (~16s) and report depth (+53% tokens) in exchange for claim-to-URL grounding checks, contradiction detection, and prompt-injection screening.

See [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for architecture and security details.
