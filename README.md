# Multi-Agent Research Assistant

[![CI](https://github.com/SohailAfridi98/multi-agent-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/SohailAfridi98/multi-agent-research-assistant/actions/workflows/ci.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SohailAfridi98/multi-agent-research-assistant/blob/main/notebooks/demo.ipynb)

A modular multi-agent AI research system built with **LangGraph**, **Gemini**, **Tavily**, and **Hybrid PDF Retrieval (PyMuPDF + FAISS + BM25)**. Specialized agents collaborate to plan subtasks, collect evidence, verify claims against raw sources, and generate cited reports. It directly addresses common single-LLM research failures—missed subtopics, hallucinated citations, and prompt injection hidden inside untrusted web or PDF sources.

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
- **Gradio UI & Offline CI**: Interactive web app (`src/research_assistant/app.py`) and 52 offline `pytest` unit tests + `ruff` checks in GitHub Actions.

## Demo Screenshots

### Dashboard Overview
![Dashboard Overview](docs/assets/dashboard_overview.png)
*Main Gradio interface featuring live status cards for all four agents, the LangGraph conditional workflow bar, and the real-time six-metric statistics strip.*

### Live Multi-Agent Workflow & Cited Report
![Live Multi-Agent Workflow](docs/assets/dashboard_workflow.png)
*Completed research run displaying green agent status cards (95% verification confidence), the `Conditional Loop: 1/2` workflow bar, and an inline-cited Final Research Report.*

### Query Controls & Verification Audit Tabs
![Verification and Audit Workspace](docs/assets/dashboard_verification.png)
*Interactive Web/PDF/Hybrid research controls, preset prompts, report export accordion, and dedicated `Agent Activity & Security` and `Source Citations` verification audit tabs.*

## Quickstart

```bash
git clone https://github.com/SohailAfridi98/multi-agent-research-assistant.git
cd multi-agent-research-assistant
python -m venv .venv
source .venv/Scripts/activate  # macOS/Linux: source .venv/bin/activate | PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env           # Add GEMINI_API_KEY and TAVILY_API_KEY to .env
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

## Live Benchmark Results (30 Questions × 6 Categories, `gemini-3.5-flash-lite` + Tavily)

Evaluated across 30 ground-truth questions (90 total runs, 0 API errors) covering AI security, technical comparisons, LangGraph architecture, conflicting evidence, citation verification, and adversarial indirect prompt injection (`python scripts/run_benchmark.py --delay 2.0`). Raw per-run records are saved in `docs/benchmark_runs.csv` and summary statistics in `docs/benchmark_summary.json`.

| Configuration | n | Comp | Cit Acc | Coverage | Support | Unsup | Contr Det | Ver Prec | Ver Rec | Mean Lat (s) | P95 Lat (s) | Est. Tokens | Cost ($) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_agent` | 30 | 100% | 100% | 88% | 100% | 0% | 0% | 80% | 97% | 11.36±4.10 | 19.53 | 4,602 | 0.0000 | 0 |
| `multi_agent_no_verification` | 30 | 100% | 100% | 98% | 100% | 0% | 0% | 77% | 97% | 29.57±5.55 | 38.11 | 15,891 | 0.0000 | 0 |
| `multi_agent_with_verification` | 30 | 100% | 100% | 98% | 98% | 2% | 0% | 82% | 100% | 38.83±9.13 | 56.06 | 15,918 | 0.0000 | 0 |

**Key Findings:**
- **+10% Evidence Coverage**: Multi-agent planning lifted topic coverage from `88%` to `98%`.
- **Verification Restores Precision & Hits 100% Recall**: Broadening search without verification slightly dropped verification precision (`80%` -> `77%`), whereas adding the independent Verification Agent achieved the highest precision (**`82%`**), **`100%` recall**, and flagged `2%` unsupported claims.
- **Latency & Token Trade-Off**: Full verification adds ~27s mean latency (P95 `56.06s`) and ~3.5x total pipeline tokens (`4,602` -> `15,918`, `$0.00` on Gemini free tier). Explicit contradiction extraction on nuanced debates (`Contr Det = 0%`) remains an active area for future improvement.

See [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for architecture and security details, and [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md) for the detailed v1/v2 benchmark audit. Licensed under the [MIT License](LICENSE).
