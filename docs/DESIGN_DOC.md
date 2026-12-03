# Design Document: Multi-Agent Research Assistant

## 1. Problem Statement
Single-LLM research responses often skip key sub-questions, cite unverified or hallucinated URLs, and blindly trust text retrieved from external web pages. This project separates planning, evidence gathering, verification, and report writing into specialized agents orchestrated via LangGraph.

## 2. System Architecture

```mermaid
flowchart TD
    A["User Query"] --> B["Planner Agent"]
    B --> C["Research Agent"]
    C --> D["Verification Agent"]
    D -- "Insufficient & loops < max" --> C
    D -- "Sufficient or max loops reached" --> E["Report Writer Agent"]
    E --> F["Final Report with Citations"]



python - << 'EOF'
from pathlib import Path

fence = "`" * 3

design_doc = f"""# Design Document: Multi-Agent Research Assistant

## 1. Problem Statement
Single-LLM research responses often skip key sub-questions, cite unverified or hallucinated URLs, and blindly trust text retrieved from external web pages. This project separates planning, evidence gathering, verification, and report writing into specialized agents orchestrated via LangGraph.

## 2. System Architecture

{fence}mermaid
flowchart TD
    A["User Query"] --> B["Planner Agent"]
    B --> C["Research Agent"]
    C --> D["Verification Agent"]
    D -- "Insufficient & loops < max" --> C
    D -- "Sufficient or max loops reached" --> E["Report Writer Agent"]
    E --> F["Final Report with Citations"]
{fence}

### Core Components
- **Orchestrator (`graph/workflow.py`)**: Manages shared `ResearchState`, conditional routing (`edges.py`), and hard `max_loops` termination.
- **Planner Agent (`agents/planner.py`)**: Decomposes the user query into structured `ResearchTask` sub-questions and search queries.
- **Research Agent (`agents/researcher.py`)**: Executes web (Tavily) or PDF (Hybrid FAISS + BM25) retrieval, deduplicates URLs, and extracts candidate claims.
- **Verification Agent (`agents/verifier.py`)**: Audits raw snippets directly, enforces URL-to-claim grounding, scores domain credibility, flags contradictions, and screens for prompt injection.
- **Report Writer Agent (`agents/writer.py`)**: Produces a cited `FinalReport`, filtering out any citation not present in retrieved evidence and surfacing gaps in `limitations`.

## 3. Security & Reliability Boundaries
- **Untrusted Data Isolation**: Retrieved web and PDF snippets are wrapped in `<untrusted_evidence>` tags and sanitized (`sanitize_untrusted_text`) to neutralize boundary-tag breakouts.
- **Prompt-Injection Screening**: `detect_prompt_injection` flags instruction overrides, secret exfiltration attempts, and tool-hijacking text in `VerificationResult.security_flags`.
- **Zero-Fabrication Guardrails**: Both `verifier.py` and `writer.py` deterministically verify claim and citation URLs against `findings.evidence`.
- **Bounded Execution**: `loop_count >= max_loops` guarantees termination even when evidence remains incomplete.

## 4. Evaluation Methodology
`evaluation/evaluator.py` compares three configurations on the same `EvalSample` dataset:
1. `single_agent`
2. `multi_agent_no_verification`
3. `multi_agent_with_verification`

Measured metrics: Task Completion Rate, Citation Accuracy, Evidence Coverage, Factual Support, Average Latency, and Estimated Token Usage.
"""

readme = f"""# Multi-Agent Research Assistant

[[https://github.com/SohailAfridi98/multi-agent-research-assistant/actions/workflows/ci.yml/badge.svg]](https://github.com/SohailAfridi98/multi-agent-research-assistant/actions/workflows/ci.yml)

A modular multi-agent AI research system built with **LangGraph**, **Gemini**, **Tavily**, and **Hybrid PDF Retrieval (PyMuPDF + FAISS + BM25)**. Specialized agents collaborate to plan subtasks, collect evidence, verify claims against raw sources, and generate cited reports.

## Architecture

{fence}mermaid
flowchart TD
    A["User Query"] --> B["Planner Agent"]
    B --> C["Research Agent (Web / PDF)"]
    C --> D["Verification Agent (Grounding + Security)"]
    D -- "Insufficient & loops < max" --> C
    D -- "Sufficient or max loops reached" --> E["Report Writer Agent"]
    E --> F["Cited Research Report"]
{fence}

## Key Features
- **LangGraph Orchestration**: Shared `ResearchState`, targeted retry queries for missing topics, and a hard `max_loops` cap.
- **Independent Verification**: Audits raw evidence snippets directly, demotes claims without valid retrieved URLs, and flags contradictions.
- **Prompt-Injection Defenses**: Sanitizes boundary tags and scans untrusted web/PDF content for instruction-override or exfiltration patterns.
- **Web + PDF Research Modes**: Live web search via Tavily and local PDF research using PyMuPDF + `BAAI/bge-small-en-v1.5` + FAISS + BM25.
- **Gradio UI & Offline CI**: Interactive web app (`src/research_assistant/app.py`) and offline `pytest` unit tests + `ruff` checks in GitHub Actions.

## Quickstart

{fence}bash
git clone https://github.com/SohailAfridi98/multi-agent-research-assistant.git
cd multi-agent-research-assistant
python -m venv .venv
source .venv/Scripts/activate
pip install -e ".[dev]"
cp .env.example .env
{fence}

### Launch the Gradio App
{fence}bash
python -m research_assistant.app
{fence}

### Run Offline Tests & Linter
{fence}bash
ruff check .
pytest -v
{fence}

### Run Evaluation Benchmark
Use `evaluate_dataset` in `src/research_assistant/evaluation/evaluator.py` to compare `single_agent`, `multi_agent_no_verification`, and `multi_agent_with_verification` on your own `EvalSample` dataset.

See [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for architecture and security details.
"""

license_text = """MIT License

Copyright (c) 2026 Sohail Afridi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

Path("docs/DESIGN_DOC.md").write_text(design_doc, encoding="utf-8")
Path("README.md").write_text(readme, encoding="utf-8")
Path("LICENSE").write_text(license_text, encoding="utf-8")
print("Wrote docs/DESIGN_DOC.md, README.md, and LICENSE.")
