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
- **Gradio UI & Offline CI**: Interactive web app (`src/research_assistant/app.py`) and 60 offline `pytest` unit tests + `ruff` checks in GitHub Actions.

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

Evaluated across 30 ground-truth questions (90 total runs, 0 API errors) covering AI security, technical comparisons, LangGraph architecture, conflicting evidence, citation verification, and adversarial indirect prompt injection (`python scripts/run_benchmark.py --delay 2.0`). Raw v2 per-run records are saved in [docs/benchmark_v2_runs.csv](docs/benchmark_v2_runs.csv) and summary statistics in [docs/benchmark_v2_summary.json](docs/benchmark_v2_summary.json) (the original v1 baseline remains preserved in [docs/benchmark_runs.csv](docs/benchmark_runs.csv) and [docs/benchmark_summary.json](docs/benchmark_summary.json), with full audit details in [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md)).

| Configuration | n | Comp | Cit Val | Coverage | Support | Unsup | Contr Prec | Contr Rec | Contr F1 | Contr Acc | Ver Prec | Ver Rec | Mean Lat (s) | P95 Lat (s) | Prov Tokens | Cost ($) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_agent` | 30 | 100% | 100% | 89% | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 10.53±3.20 | 16.08 | 3,126 | 0.0000 | 0 |
| `multi_agent_no_verification` | 30 | 100% | 100% | 98% | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 26.64±5.57 | 35.91 | 9,852 | 0.0000 | 0 |
| `multi_agent_with_verification` | 30 | 100% | 100% | 97% | 98% | 2% | 40% | 40% | 40% | 80% | 95% | 100% | 31.51±7.98 | 53.37 | 17,289 | 0.0000 | 0 |

**Key Findings:**
- **+8–9% Evidence Coverage**: Multi-agent planning lifted topic coverage from `89%` to `97%–98%`.
- **Claim Verification vs. Contradiction Classification**: On `multi_agent_with_verification`, claim-level verification achieved **`95%`** precision, **`100%`** recall, and **`98%`** factual support (`2%` unsupported claims flagged). Separately, binary contradiction classification across all 30 questions (`5` positive `CNF-01`–`CNF-05` + `25` negative; `TP=2, FP=3, TN=22, FN=3`, `0` excluded) achieved **`40%`** precision, **`40%`** recall (up from `0%` in v1), **`40.0%`** F1, and **`80.0%`** accuracy; verification-only metrics are reported as `N/A` on unverified baselines.
- **True Provider-Reported Latency & Token Trade-Off**: Measured directly via Gemini `usage_metadata`, full verification increases mean latency from `10.53s` to `31.51s` (P95 `53.37s`) and provider tokens from `3,126` to `17,289` (~5.5x overhead, `$0.00` on Gemini free tier).

*Diagnostic benchmark limitation: `Cit Val` verifies retrieved-URL provenance rather than semantic claim entailment, `Coverage` uses lexical substring matching, and this 30-question diagnostic set grades 2 labeled claims per question (`5` positive / `25` negative contradiction items).*

See [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for architecture and security details, and [docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md) for the detailed v1/v2 benchmark audit. Licensed under the [MIT License](LICENSE).
