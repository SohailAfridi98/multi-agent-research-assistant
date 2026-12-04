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
```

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

Measured metrics:
- **All configurations**: Task Completion Rate, Citation Validity (`citation_validity`, alias `citation_accuracy` — URL grounding against retrieved evidence, not semantic entailment), Lexical Evidence Coverage (`evidence_coverage`), Latency (mean/std/P95), and Provider vs. Estimated Token Usage.
- **Verification-enabled configuration only (`multi_agent_with_verification`)**: Factual Support and Unsupported Claim Rate (over a shared deduplicated claim population), Contradiction Classification (TP/FP/TN/FN, `contradiction_precision`, `contradiction_recall`, `contradiction_f1`, `contradiction_accuracy`, plus excluded-record count), and Claim Verification (`verification_precision`, `verification_recall` via polarity-aware greedy 1-to-1 matching).

See [BENCHMARK_AUDIT.md](BENCHMARK_AUDIT.md) for exact formulas, denominators, failed/missing record handling, and metric limitations.
