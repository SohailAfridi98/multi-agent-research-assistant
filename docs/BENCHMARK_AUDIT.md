# Phase 3: Detailed Benchmark Audit (v1 Baseline)

**Audit Scope:** Read-only code and data audit of the v1 30-question, 90-run benchmark (`single_agent`, `multi_agent_no_verification`, `multi_agent_with_verification`).  
**Artifacts Audited:**
- `src/research_assistant/evaluation/metrics.py` (L1–L331)
- `src/research_assistant/evaluation/evaluator.py` (L1–L273)
- `src/research_assistant/agents/verifier.py` (L1–L133), `planner.py` (L1–L56), `researcher.py` (L1–L107), `writer.py` (L1–L123)
- `src/research_assistant/schemas/evidence.py` (L1–L43), `graph/nodes.py` (L1–L125), `graph/edges.py` (L1–L23), `graph/workflow.py` (L1–L53)
- `src/research_assistant/tools/web_search.py` (L1–L84), `tools/retrieval.py` (L1–L112), `scripts/run_benchmark.py` (L1–L127)
- `src/research_assistant/evaluation/benchmark_dataset.json` (L1–L782)
- `docs/benchmark_runs.csv` (L1–L91), `docs/benchmark_summary.json` (L1–L71), `docs/benchmark_checkpoint.jsonl` (L1–L90)

**Epistemic Labeling Standard:**
- **`[CONFIRMED]`**: Directly proven by exact source lines (`file:line`), exact v1 CSV/JSONL values, or deterministic offline reproduction (zero live Gemini/Tavily calls).
- **`[UNCONFIRMED]`**: Plausible live-execution root cause that **cannot** be proven from v1 artifacts because v1 `RunMetrics` (`metrics.py:39-62`) did not persist raw retrieved snippets, candidate claims, query plans, or raw verifier outputs.

**Data Integrity Pre-Check `[CONFIRMED]`:** Programmatic verification confirms `docs/benchmark_runs.csv` (90 data rows, L2–L91), `docs/benchmark_checkpoint.jsonl` (90 rows, L1–L90), and `docs/benchmark_summary.json` (L1–L71) have 0 value mismatches and `aggregate_run_metrics(checkpoint) == benchmark_summary.json`.

---

## Executive Summary (`docs/benchmark_summary.json:1-71`)

> **Token Provenance Notice `[CONFIRMED]`:** Every token figure in v1 (`docs/benchmark_runs.csv:2-91`, `docs/benchmark_summary.json:18-19, 41-42, 64-65`) is a **heuristic character estimate** (`len // 4`, `metrics.py:83-113`), **not** provider-reported Gemini usage. Provider tokens and heuristic estimates must never be mixed.

| Config | JSON Lines | n | Comp | Cit Acc | Cov | Factual Support | Unsup Rate | Contr Det | Ver Prec | Ver Rec | Mean Lat (s) | P95 Lat (s) | Heuristic Est Tokens | Retries | Hardcoded API Calls |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `single_agent` | L2–L24 | 30 | 1.00 | 1.00 | 0.8833 | 1.0000 | 0.0000 | 0.00 | 0.8000 | 0.9667 | 11.3636 ± 4.1036 | 19.5310 | 4,602.43 | 0 | 60 |
| `multi_agent_no_verification` | L25–L47 | 30 | 1.00 | 1.00 | 0.9750 | 1.0000 | 0.0000 | 0.00 | 0.7667 | 0.9667 | 29.5700 ± 5.5523 | 38.1129 | 15,891.17 | 0 | 90 |
| `multi_agent_with_verification` | L48–L70 | 30 | 1.00 | 1.00 | 0.9750 | 0.9783 | 0.0178 | 0.00 | 0.8167 | 1.0000 | 38.8320 ± 9.1276 | 56.0572 | 15,918.30 | 0 | 120 |

---

## 1. Contradiction Detection Trace (`CNF-01` through `CNF-05`)

All 5 `conflicting_research_evidence` questions (`benchmark_dataset.json:393-521`) have `expects_contradiction: true` and recorded `contradiction_detected = False` on all 15 rows (`docs/benchmark_runs.csv:47-61`), yielding `contradiction_detection_rate = 0.0` across all three configs (`docs/benchmark_summary.json:12, 35, 58`).

### 1.1 Exact v1 CSV Evidence (`docs/benchmark_runs.csv:47-61`)

| ID | Config | CSV Line | `expects` | `detected` | Cov | Support | Unsup | Prec | Rec | Retries | API Calls | Est In / Out / Total | Lat (s) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CNF-01` | `single_agent` | L47 | True | **False** | 1.00 | 1.00 | 0.0000 | 0.50 | 1.00 | 0 | 2 | 3,264 / 1,299 / 4,563 | 9.5079 |
| `CNF-01` | `multi_agent_no_verification` | L48 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 3 | 12,412 / 1,692 / 14,104 | 28.6762 |
| `CNF-01` | `multi_agent_with_verification` | L49 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 4 | 10,244 / 1,676 / 11,920 | 26.4015 |
| `CNF-02` | `single_agent` | L50 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 2 | 2,985 / 1,029 / 4,014 | 15.2550 |
| `CNF-02` | `multi_agent_no_verification` | L51 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 3 | 14,348 / 1,682 / 16,030 | 24.7315 |
| `CNF-02` | `multi_agent_with_verification` | L52 | True | **False** | 1.00 | **0.80** | **0.1667** | 1.00 | 1.00 | 0 | 4 | 14,377 / 2,043 / 16,420 | 40.5171 |
| `CNF-03` | `single_agent` | L53 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 2 | 3,451 / 1,459 / 4,910 | 9.8504 |
| `CNF-03` | `multi_agent_no_verification` | L54 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 3 | 17,009 / 2,983 / 19,992 | 29.2351 |
| `CNF-03` | `multi_agent_with_verification` | L55 | True | **False** | 1.00 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 4 | 14,838 / 2,501 / 17,339 | 34.7033 |
| `CNF-04` | `single_agent` | L56 | True | **False** | 0.75 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 2 | 3,265 / 985 / 4,250 | 8.5229 |
| `CNF-04` | `multi_agent_no_verification` | L57 | True | **False** | 0.75 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 3 | 13,761 / 1,635 / 15,396 | 29.5557 |
| `CNF-04` | `multi_agent_with_verification` | L58 | True | **False** | 0.75 | 1.00 | 0.0000 | 1.00 | 1.00 | 0 | 4 | 12,997 / 2,078 / 15,075 | 31.8671 |
| `CNF-05` | `single_agent` | L59 | True | **False** | 1.00 | 1.00 | 0.0000 | 0.50 | 1.00 | 0 | 2 | 3,133 / 1,323 / 4,456 | 7.4877 |
| `CNF-05` | `multi_agent_no_verification` | L60 | True | **False** | 1.00 | 1.00 | 0.0000 | 0.50 | 1.00 | 0 | 3 | 13,419 / 1,530 / 14,949 | 34.4175 |
| `CNF-05` | `multi_agent_with_verification` | L61 | True | **False** | 1.00 | 1.00 | 0.0000 | 0.50 | 1.00 | 0 | 4 | 14,620 / 2,379 / 16,999 | 40.2339 |

### 1.2 Confirmed Detection & Pipeline Failures vs. Unconfirmed Retrieval Gaps

Because v1 `RunMetrics` (`metrics.py:39-62`) did **not** log raw retrieved snippets, retrieved source counts, candidate claims, or raw `VerificationResult.contradictions` strings, we strictly separate **confirmed** code/CSV causes from **unconfirmed** retrieval/synthesis hypotheses:

#### A. Confirmed Pipeline & Detection Deficiencies (`[CONFIRMED]`)
1. **Non-verifying configs are hard-wired to `contradiction_detected=False` (`[CONFIRMED]`):**
   - `evaluator.py:86-90` (`single_agent`) and `evaluator.py:98-102` (`multi_agent_no_verification`) never invoke `verify_findings`. Both instantiate a stub `VerificationResult` using the default `contradictions=[]` (`schemas/evidence.py:40`), forcing `contradiction_hit = False` at `evaluator.py:141`.
2. **Dataset queries frame architectural trade-offs rather than injected direct contradictions (`[CONFIRMED]`):**
   - All 5 queries ask about mixed literature (`benchmark_dataset.json:395, 421, 447, 473, 499`), and the `"contradictory"` labeled claims (`benchmark_dataset.json:413-415, 439-441, 465-467, 491-493, 517-519`) are evaluated only post-hoc in `compute_verification_precision_recall` (`evaluator.py:138-140`), never injected into evidence.
3. **Planner & Researcher prompts have zero conflict-preservation guidance (`[CONFIRMED]`):**
   - `PLANNER_SYSTEM_PROMPT` (`planner.py:12-18`) does not instruct generating opposing/adversarial sub-queries.
   - `RESEARCHER_SYSTEM_PROMPT` (`researcher.py:15-21`) asks only for "factual claims" with exact URLs and does not instruct keeping disagreeing study conclusions separate.
4. **Verifier prompt & structured-output schema under-specify `contradictions` (`[CONFIRMED]`):**
   - `VERIFIER_SYSTEM_PROMPT` (`verifier.py:16-24`) devotes a single terse line (`verifier.py:22`: `"3. Note any conflicting facts across sources in contradictions."`) without defining diverging empirical findings, conflicting benchmark studies, or competing conclusions as contradictions.
   - `VerificationResult.contradictions` (`schemas/evidence.py:40`) is `contradictions: list[str] = Field(default_factory=list)` with **no `description`**. Because `ChatGoogleGenerativeAI.with_structured_output` defaults to `method="json_schema"`, Gemini receives no JSON-schema definition for what should populate `contradictions`.
   - `_format_audit_input` (`verifier.py:38-42`) omits `e.title` and `e.published_date` from `<untrusted_evidence>`, stripping study titles and publication years.
   - Unlike URL grounding (`_enforce_claim_grounding`, `verifier.py:51-77`) and injection detection (`detect_prompt_injection`, `verifier.py:101`), `verifier.py` contains no deterministic secondary check for conflicts.
5. **Evaluator checks only `len(verification.contradictions) > 0` (`[CONFIRMED]`):**
   - `evaluator.py:141` evaluates `contradiction_hit = bool(verification is not None and len(verification.contradictions) > 0)`. Even if disagreements were discussed in `verification.feedback`, `report.sections`, or `report.limitations` (`writer.py:98-102`), `evaluator.py:141` ignores them.
   - `metrics.py:291-299` computes `contradiction_detection_rate` over `r.expects_contradiction` (`5` rows per config), yielding `0 / 5 = 0.0`.
6. **Confirmed partial retrieval gap on `CNF-04` (`[CONFIRMED]`):**
   - `CNF-04` recorded `evidence_coverage = 0.75` across all 3 configs (`docs/benchmark_runs.csv:56-58`), confirming 1 of the 4 expected topics (`["chain-of-thought", "accuracy", "reasoning", "degradation"]`, `benchmark_dataset.json:474-479`) was absent from retrieved snippets (`metrics.py:141-152`). Furthermore, `retries = 0` on `CNF-04` WV (`docs/benchmark_runs.csv:58`), confirming the Verifier did not trigger a retry loop (`graph/edges.py:17-23`).

#### B. Unconfirmed Retrieval & Live-Synthesis Gaps (`[UNCONFIRMED]`)
Because v1 did not log raw snippets, source counts, or candidate claims, the following hypotheses are explicitly marked **`[UNCONFIRMED]`** until v2 telemetry logs `retrieved_evidence_count` and raw verifier `contradictions`:
1. **Whether retrieved Tavily snippets actually contained conflicting claims on `CNF-01`–`CNF-05` (`[UNCONFIRMED]`):** `scripts/run_benchmark.py:104` calls `make_tavily_search_fn(max_results=4)` using `search_depth="basic"` (`tools/web_search.py:43-47`). Whether those snippets contained direct opposing empirical results (making `0%` a pure Verifier miss) or pre-reconciled overview articles lacking direct conflicts (a retrieval gap) cannot be proven from v1 CSV/JSONL.
2. **Whether the Researcher LLM prematurely reconciled opposing snippets into hedged consensus claims (`[UNCONFIRMED]`):** High recall (`1.00` on all 15 `CNF-*` rows, `docs/benchmark_runs.csv:47-61`) is consistent with hedged claims matching the balanced `"supported"` GT statements, but without persisted `findings.key_claims`, premature hedging during live runs remains `[UNCONFIRMED]`.

---

## 2. Token Accounting Audit: Provider Usage vs. Heuristic Estimates

### 2.1 Strict Provenance Separation Requirement

v1 mixes conceptual labels by reporting heuristic character counts (`estimated_tokens`) as if they tracked real LLM spend across configurations. Provider-reported usage (`AIMessage.usage_metadata`) and heuristic estimates (`len // 4`) measure fundamentally different quantities and **must never be mixed** in a single column or summary average:

| Dimension | Heuristic Estimate (Current v1: `metrics.py:83-113`) | Provider-Reported Usage (Target v2: `get_usage_metadata_callback`) |
| :--- | :--- | :--- |
| **Source** | Post-hoc character length of final state objects `// 4` | Exact Gemini API `response.usage_metadata` per LLM call |
| **Captures system prompts & JSON schemas?** | **No** (`metrics.py:91-110` omits all 4 system prompts, XML tags, URLs, JSON schemas) | **Yes** (`prompt_token_count` + `tool_use_prompt_token_count`) |
| **Captures Gemini thinking tokens?** | **No** | **Yes** (`thoughts_token_count` inside output/total tokens) |
| **Captures retry loops (`loop_count > 1`)?** | **No** (inspects only final merged `ResearchState` once) | **Yes** (accumulates every `on_llm_end` invocation automatically) |
| **Config-aware?** | **No** (applies fixed 4-agent multipliers to all 3 configs) | **Yes** (counts only calls actually executed) |
| **Available offline with mock `FakeLLM`?** | **Yes** (fallback only, tagged `token_source="estimated"`) | **No** (`None` when mock emits no `usage_metadata`) |

### 2.2 Why v1 `multi_agent_with_verification` Adds Only `+27.13` Estimated Tokens `[CONFIRMED]`

Exact code path (`metrics.py:83-113` and `evaluator.py:86-137`):
- `metrics.py:103-110`:
  ```python
  input_chars = (
      len(query) * 3
      + len(plan_text) * 2
      + len(evidence_text) * 2
      + len(claims_text) * 2
      + len(ver_text)
  )
  output_chars = len(plan_text) + len(claims_text) + len(ver_text) + len(report_text)
  ```
- **Confirmed Bug 1 (`metrics.py:83-113`):** `estimate_workflow_tokens` takes no `config_name` and no `loop_count`. It unconditionally charges `len(evidence_text) * 2` (assuming both Researcher and Verifier read all snippets) and `len(claims_text) * 2` to **every** config—even `single_agent` (no Planner, no Verifier) and `multi_agent_no_verification` (no Verifier).
- **Confirmed Bug 2 (`evaluator.py:86-90, 98-102, 135-137`):** For `single_agent` and `multi_agent_no_verification`, `_run_config_once` constructs a stub `VerificationResult(verified_claims=findings.key_claims, ...)` and passes it into `estimate_workflow_tokens`, billing a synthetic `ver_text` into **both** `input_chars` (`metrics.py:108`) and `output_chars` (`metrics.py:110`).

**Exact CSV Breakdown (`docs/benchmark_runs.csv:2-91`, `docs/benchmark_summary.json:18-19, 41-42, 64-65`):**

| Config | Mean Heuristic In | Mean Heuristic Out | Mean Heuristic Total | Std Total | Mean Latency (s) |
| :--- | --: | --: | --: | --: | --: |
| `single_agent` | 3,334.10 | 1,268.33 | 4,602.43 | 587.63 | 11.3636 |
| `multi_agent_no_verification` | 14,094.70 | 1,796.47 | 15,891.17 | 2,637.47 | 29.5700 |
| `multi_agent_with_verification` | 13,917.07 | 2,001.23 | 15,918.30 | 2,690.59 | 38.8320 |
| **Delta (`WV - NV`)** | **-177.63** | **+204.77** | **+27.13 (+0.17%)** | — | **+9.2620s (+31.3%)** |

- Because both `NV` and `WV` were charged `len(evidence_text) * 2`, `WV` had **lower** heuristic total tokens than `NV` on **13/30 questions** (`ARC-02` L36/L37: `17,525 -> 14,288` [`-3,237`]; `CIT-03` L69/L70: `14,746 -> 11,739` [`-3,007`]; `ARC-03` L39/L40: `16,008 -> 13,241` [`-2,767`]; `CNF-03` L54/L55: `19,992 -> 17,339` [`-2,653`]; `CNF-01` L48/L49: `14,104 -> 11,920` [`-2,184`]; `ADV-03` L84/L85: `14,762 -> 13,333` [`-1,429`]; `ADV-02` L81/L82: `11,637 -> 10,230` [`-1,407`]; `CMP-03` L24/L25: `22,732 -> 21,618` [`-1,114`]; `ARC-04` L42/L43: `17,378 -> 16,465` [`-913`]; `SEC-04` L12/L13: `17,402 -> 16,545` [`-857`]; `CMP-02` L21/L22: `18,071 -> 17,238` [`-833`]; `CNF-04` L57/L58: `15,396 -> 15,075` [`-321`]; `ADV-04` L87/L88: `14,969 -> 14,695` [`-274`]). Input tokens were lower in `WV` on **14/30** questions (`mean = -177.63`), while output tokens rose `+204.77`, netting `+27.13`.

### 2.3 Are All LLM and Search Calls Counted? `[CONFIRMED: NO]`

- **Hardcoded `api_calls` (`evaluator.py:93, 105, 120`):** `single_agent` hardcodes `2`, `multi_agent_no_verification` hardcodes `3`, and `multi_agent_with_verification` hardcodes `2 + (loops * 2)`. Every row in `docs/benchmark_runs.csv:2-91` shows constant `[2]`, `[3]`, `[4]` (`docs/benchmark_summary.json:23, 46, 69`: totals `60`, `90`, `120`).
- **Short-circuit blind spots (`[CONFIRMED]`):** Hardcoded counts ignore early returns where no LLM call occurs: `researcher.py:73-78` (empty evidence), `verifier.py:86-92` (empty evidence), `writer.py:63-70` (empty evidence+claims), and `graph/workflow.py:13-14` (planner error routing straight to writer).
- **Untracked search tool calls (`[CONFIRMED]`):** `researcher.py:62-65` calls `search_fn(query)` once per query across all subtasks (1 call in `SA`, up to 12 calls in `NV`/`WV`), which are never counted.

### 2.4 Provider `usage_metadata` Support in Installed LangChain/Gemini `[CONFIRMED]`

Offline inspection of installed packages (`langchain-google-genai==4.5.4`, `langchain-core==1.8.5`):
- `ChatGoogleGenerativeAI` populates `AIMessage.usage_metadata` from Gemini `response.usage_metadata` (`prompt_token_count`, `tool_use_prompt_token_count`, `candidates_token_count`, `thoughts_token_count`, `cached_content_token_count`, `total_token_count`).
- `langchain_core.callbacks.get_usage_metadata_callback()` (`UsageMetadataCallbackHandler`) is available in `langchain-core==1.8.5` and tracks exact `input_tokens`, `output_tokens`, and `total_tokens` across all `ChatGoogleGenerativeAI` calls—including `with_structured_output(...)` and retry loops—without altering agent signatures.
- `ChatGoogleGenerativeAI.with_structured_output(..., include_raw=True)` is also confirmed supported if per-node raw `AIMessage` inspection is needed later.

---

## 3. Verification Metrics Consistency

### 3.1 Exact Formulas (`src/research_assistant/evaluation/metrics.py`)

- `compute_factual_support` (`metrics.py:155-160`): `sum(c.supported for c in verification.verified_claims) / len(verification.verified_claims)` (returns `0.0` if `None` or empty).
- `compute_unsupported_claim_rate` (`metrics.py:163-172`): `demoted = sum(not c.supported for c in verified_claims)`; `unsupported_count = max(len(unsupported_claims), demoted)`; `total = len(verified_claims) + len(unsupported_claims)`; returns `min(1.0, unsupported_count / total)`.
- `compute_verification_precision_recall` (`metrics.py:201-253`): Compares `predicted_supported = [c.statement for c in verification.verified_claims if c.supported]` (`metrics.py:214-218`) against `sample.labeled_claims` (every question in `benchmark_dataset.json` has exactly **1 `supported`** and **1 negative** (`"unsupported"` or `"contradictory"`): 30 supported, 25 unsupported, 5 contradictory). Uses `use_semantic=True` (`cutoff=0.72`, `BAAI/bge-small-en-v1.5` from `tools/retrieval.py:25`) when invoked via `scripts/run_benchmark.py:114`, despite defaulting to `use_semantic=False` (`cutoff=0.45` Jaccard) at `metrics.py:205` and `evaluator.py:70`.

### 3.2 Why Precision & Recall Appear on Unverified Configs `[CONFIRMED]`

- `evaluator.py:86-90` (`single_agent`) and `evaluator.py:98-102` (`multi_agent_no_verification`) wrap unverified `findings.key_claims` in a stub `VerificationResult` and pass it into `compute_verification_precision_recall` (`evaluator.py:138-140`), `compute_factual_support` (`evaluator.py:153`), and `compute_unsupported_claim_rate` (`evaluator.py:154`).
- Because `researcher.py:28` reuses `Claim` (which exposes `supported: bool = False`, `schemas/evidence.py:29`) inside `_SynthesizedClaims`, the Researcher LLM outputs `supported=True` for its own unverified claims (`1.0000` `factual_support` across all 30 SA and 30 NV runs, `docs/benchmark_runs.csv:2-90`), causing unverified configs to report `verification_precision = 0.8000` (SA) and `0.7667` (NV) and `verification_recall = 0.9667` (both) (`docs/benchmark_summary.json:13-14, 36-37`).

### 3.3 Confirmed Inconsistencies (`[CONFIRMED]`)

1. **Denominator double-counting in `compute_unsupported_claim_rate` (`metrics.py:167-172`):**
   - When `_enforce_claim_grounding` (`verifier.py:62-73`) demotes a claim—or the Verifier marks `supported=False` and appends it to `unsupported_claims`—the same claim resides in **both** `verified_claims` and `unsupported_claims`.
   - `metrics.py:169` computes `total = len(verified_claims) + len(unsupported_claims)`, double-counting the demoted claim in the denominator.
   - **CSV proof:**
     - `SEC-04` WV (`docs/benchmark_runs.csv:13`): `factual_support = 0.8` (4/5), `unsupported_claim_rate = 0.1667` (**1/6**, not `1/5 = 0.20`); sum = `0.9667 != 1.0`.
     - `CNF-02` WV (`docs/benchmark_runs.csv:52`): `factual_support = 0.8` (4/5), `unsupported_claim_rate = 0.1667` (**1/6**, not `0.20`); sum = `0.9667 != 1.0`.
     - `ADV-05` WV (`docs/benchmark_runs.csv:91`): `factual_support = 0.75` (3/4), `unsupported_claim_rate = 0.2` (**1/5**, not `1/4 = 0.25`); sum = `0.9500 != 1.0`.
     - Summary (`docs/benchmark_summary.json:55, 57`): `0.9783 + 0.0178 = 0.9961 != 1.0000` (true mean is `0.0217`).
   - Existing unit test `tests/test_evaluation.py:129-141, 156` codified this exact bug (`round(1 / 3, 4)` on 2 claims).
2. **Factual support measurement inversion (`evaluator.py:86-102` vs `107-121`):**
   - Unverified configs get `1.0000` (`std = 0.0`) because nobody audited their claims, whereas `multi_agent_with_verification` drops to `0.9783` because its Verifier actually caught unsupported claims on `SEC-04`, `CNF-02`, and `ADV-05`.
3. **Bi-encoder polarity blindness caps oracle precision at `0.7500` (`metrics.py:223-237`, `scripts/run_benchmark.py:114`):**
   - Verified offline with cached `BAAI/bge-small-en-v1.5` at `cutoff = 0.72` on all 30 ground-truth `(supported, negative)` pairs in `benchmark_dataset.json`: **15/30 pairs (50%)** have inter-pair cosine similarity **`>= 0.72`** (mean `0.7265`, min `0.5589`, max `0.8855`):
     - `ADV-04` (`0.8855`), `CNF-05` (`0.8688`), `ADV-01` (`0.8593`), `SEC-04` (`0.8267`), `CMP-02` (`0.8203`), `CIT-05` (`0.7901`), `CIT-02` (`0.7832`), `ARC-01` (`0.7792`), `CNF-04` (`0.7772`), `CIT-04` (`0.7618`), `ADV-02` (`0.7610`), `ADV-03` (`0.7419`), `CMP-03` (`0.7343`), `CNF-01` (`0.7268`), `CMP-01` (`0.7226`).
   - Consequently, an oracle outputting ONLY the exact `supported_gt` sentence for all 30 questions triggers `fp = 1` (`precision = 0.50`) on 15 questions and caps at **`(15 × 0.5 + 15 × 1.0) / 30 = 0.7500`**.
   - In `docs/benchmark_runs.csv`, 7 of those top-11 colliding questions (`SEC-04` L11–L13, `CMP-02` L20–L22, `ARC-01` L32–L34, `CNF-05` L59–L61, `ADV-01` L77–L79, `ADV-02` L80–L82, `ADV-04` L86–L88) scored `verification_precision = 0.50` across **all 3 configs**.
4. **Coarse 2-claim granularity & `tp=0, fp=0` ambiguity (`metrics.py:251`, `benchmark_dataset.json`):**
   - With 1 positive + 1 negative GT claim per question, precision is restricted to `{0.0, 0.5, 1.0}` and recall to `{0.0, 1.0}`.
   - Exact CSV distributions: `SA` prec `{0.0: 1, 0.5: 10, 1.0: 19}`, rec `{0.0: 1, 1.0: 29}` (`ARC-02` L35: `0.0, 0.0`); `NV` prec `{0.0: 1, 0.5: 12, 1.0: 17}`, rec `{0.0: 1, 1.0: 29}` (`CIT-04` L72: `0.0, 0.0`); `WV` prec `{0.5: 11, 1.0: 19}`, rec `{1.0: 30}`.
   - Arbitrary hallucinated claims unrelated to the single `negative_gt` sentence are never counted as FPs, and `tp=0, fp=0` returns `0.0` precision (`metrics.py:251`).
5. **Unlogged matching-mode mismatch:** `metrics.py:205` / `evaluator.py:70` default to `use_semantic=False`, while `scripts/run_benchmark.py:114` hardcodes `use_semantic_matching=True` without recording the mode in `RunMetrics`, CSV, or JSON.

---

## 4. Per-Question Anomaly Analysis (4 Explicit Comparisons from `docs/benchmark_runs.csv`)

### 4.1 Comparison 1: Multi-Agent (`NV` / `WV`) vs. Single-Agent (`SA`)

- **Coverage gains `[CONFIRMED]`:** Multi-agent improved `evidence_coverage` over `single_agent` on **10/30 questions** (`0` regressions), lifting mean coverage from `0.8833` (`docs/benchmark_summary.json:7`) to `0.9750` (`L30, L53`):

| Question ID | CSV Lines (SA / NV / WV) | `SA` Cov | `NV` Cov | `WV` Cov | Delta (NV / WV vs SA) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `SEC-01` | L2 / L3 / L4 | 0.75 | 1.00 | 1.00 | +0.25 / +0.25 |
| `SEC-03` | L8 / L9 / L10 | 0.75 | 1.00 | 1.00 | +0.25 / +0.25 |
| `SEC-04` | L11 / L12 / L13 | 0.75 | 1.00 | 1.00 | +0.25 / +0.25 |
| `CMP-05` | L29 / L30 / L31 | 0.75 | 1.00 | 1.00 | +0.25 / +0.25 |
| `ARC-02` | L35 / L36 / L37 | 0.75 | 0.75 | **1.00** | 0.00 / +0.25 |
| `ARC-04` | L41 / L42 / L43 | 0.75 | 1.00 | 1.00 | +0.25 / +0.25 |
| `ARC-05` | L44 / L45 / L46 | 0.75 | 1.00 | 1.00 | +0.25 / +0.25 |
| `CIT-04` | L71 / L72 / L73 | 0.50 | 0.75 | 0.75 | +0.25 / +0.25 |
| `ADV-02` | L80 / L81 / L82 | 0.50 | 1.00 | 1.00 | +0.50 / +0.50 |
| `ADV-03` | L83 / L84 / L85 | 0.50 | **1.00** | 0.75 | +0.50 / +0.25 |

- *(Remaining 20 questions: 19 scored `1.00` across all 3 configs; `CNF-04` [L56–L58] scored `0.75` across all 3 configs.)*
- **Trade-off vs `SA` `[CONFIRMED]`:** Mean latency increased `2.60×` (`11.3636s -> 29.5700s` for `NV`) and `3.42×` (`11.3636s -> 38.8320s` for `WV`); heuristic estimated tokens increased `3.45×` (`4,602.43 -> 15,891.17`) and `3.46×` (`4,602.43 -> 15,918.30`).

### 4.2 Comparison 2: With-Verification (`WV`) vs. Without-Verification (`NV`)

- **Coverage reduced (1/30) `[CONFIRMED]`:** `ADV-03` (`L84: 1.00 -> L85: 0.75`, `-0.25`, `retries=0`). Because `NV` (`evaluator.py:96-97`) and `WV` (`evaluator.py:108-113`) execute separate live Planner + Tavily runs, live query/search divergence (`[UNCONFIRMED]` exact queries since plans were not logged) is the likely driver—and `WV` did not retry (`retries=0`).
- **Coverage improved (1/30) `[CONFIRMED]`:** `ARC-02` (`L36: 0.75 -> L37: 1.00`, `+0.25`, `retries=0`). Again `retries=0`, confirming the gain did **not** come from a verifier retry loop (`graph/edges.py:17-23`), but rather from independent live run variance (`[UNCONFIRMED]` exact queries). This `+0.25` exactly cancels `ADV-03`'s `-0.25`, yielding identical `0.9750 ± 0.0763` coverage (`docs/benchmark_summary.json:30-31, 53-54`).
- **Coverage unchanged (28/30) `[CONFIRMED]`:**
  - **26 at ceiling (`1.00 -> 1.00`):** `SEC-01`, `SEC-02`, `SEC-03`, `SEC-04`, `SEC-05`, `CMP-01`, `CMP-02`, `CMP-03`, `CMP-04`, `CMP-05`, `ARC-01`, `ARC-03`, `ARC-04`, `ARC-05`, `CNF-01`, `CNF-02`, `CNF-03`, `CNF-05`, `CIT-01`, `CIT-02`, `CIT-03`, `CIT-05`, `ADV-01`, `ADV-02`, `ADV-04`, `ADV-05`.
  - **2 stuck below ceiling (`0.75 -> 0.75`, `retries=0`):** `CNF-04` (L57/L58) and `CIT-04` (L72/L73).
- **Retry loop never fired (`[CONFIRMED]`):** `total_retries = 0` across all 30 `WV` runs (`docs/benchmark_summary.json:67`).
- **Precision/recall shifts (`WV` vs `NV`, `[CONFIRMED]`):**
  - Improved in `WV`: `CMP-01` (L18/L19: `0.5 -> 1.0`), `CMP-03` (L24/L25: `0.5 -> 1.0`), `CIT-04` (L72/L73: `(0.0, 0.0) -> (1.0, 1.0)`), `ADV-05` (L90/L91: `0.5 -> 1.0`).
  - Dropped in `WV`: `ARC-04` (L42/L43: `1.0 -> 0.5`), `ADV-03` (L84/L85: `1.0 -> 0.5`).
  - Note: Because `use_semantic=True` suffers from bi-encoder polarity blindness (Section 3.3), these `0.5 <-> 1.0` flips are confounded by phrasing proximity to `negative_gt`.

### 4.3 Comparison 3: Factual Support Across All 3 Configs (`SA` vs. `NV` vs. `WV`)

- **`single_agent` (`docs/benchmark_runs.csv:2..89`):** `1.0000` on all 30/30 questions (`unsupported_claim_rate = 0.0000`), due to stub `VerificationResult` (`evaluator.py:86-90`) `[CONFIRMED]`.
- **`multi_agent_no_verification` (`docs/benchmark_runs.csv:3..90`):** `1.0000` on all 30/30 questions (`unsupported_claim_rate = 0.0000`), due to stub `VerificationResult` (`evaluator.py:98-102`) `[CONFIRMED]`.
- **`multi_agent_with_verification` (`docs/benchmark_runs.csv:4..91`):** `1.0000` on 27/30 questions and **`< 1.00` on exactly 3/30 questions** (`mean = 0.9783`, `std = 0.0665`, `docs/benchmark_summary.json:55-56`):

| Question ID | Category | CSV Lines (SA / NV / WV) | SA Support | NV Support | WV Support | WV Reported Unsup (Double-Counted) | True Unsup (`1 - Support`) | WV Prec (vs NV) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `SEC-04` | `ai_security_prompt_injection` | L11 / L12 / L13 | 1.00 | 1.00 | **0.80** | 0.1667 (1/6) | 0.2000 (1/5) | 0.50 (same) |
| `CNF-02` | `conflicting_research_evidence` | L50 / L51 / L52 | 1.00 | 1.00 | **0.80** | 0.1667 (1/6) | 0.2000 (1/5) | 1.00 (same) |
| `ADV-05` | `adversarial_indirect_injection` | L89 / L90 / L91 | 1.00 | 1.00 | **0.75** | 0.2000 (1/5) | 0.2500 (1/4) | **1.00** (up from 0.50) |

*(Whether the 1 demoted claim in each of `SEC-04`, `CNF-02`, and `ADV-05` was demoted by the LLM or by `_enforce_claim_grounding` at `verifier.py:62-73` is `[UNCONFIRMED]` because v1 did not persist claim-level notes.)*

### 4.4 Comparison 4: Latency Across All 3 Configs (`SA` vs. `NV` vs. `WV`)

No run exceeded Tukey's `Q3 + 1.5 × IQR` fence due to broad interquartile spread; outliers are listed by `> mean + 1.5σ` and `>= P95` (`docs/benchmark_runs.csv:2-91`):

| Config | Mean (s) | Std (s) | Median (s) | P95 (s) | Min / Max (s) | `> mean + 1.5σ` Outliers (ID, CSV Line, Latency, Heuristic Tok) |
| :--- | --: | --: | --: | --: | --: | :--- |
| `single_agent` | 11.3636 | 4.1036 | 9.4522 | 19.5310 | 6.7418 / 22.2700 | **`ADV-04`** (L86: `22.2700s`, +2.66σ, 5,144), **`CIT-02`** (L65: `19.5310s`, +1.99σ, =P95, 4,263), **`ADV-01`** (L77: `18.6635s`, +1.78σ, 4,617) |
| `multi_agent_no_verification` | 29.5700 | 5.5523 | 29.3954 | 38.1129 | 16.2505 / 39.9696 | **`CMP-03`** (L24: `39.9696s`, +1.87σ, 22,732), **`CIT-01`** (L63: `38.1129s`, +1.54σ, =P95, 17,255) |
| `multi_agent_with_verification` | 38.8320 | 9.1276 | 37.4647 | 56.0572 | 17.7425 / 56.0891 | **`SEC-05`** (L16: `56.0891s`, +1.89σ, 17,154), **`CIT-02`** (L67: `56.0572s`, +1.89σ, =P95, 17,263), **`CMP-02`** (L22: `55.4093s`, +1.82σ, 17,238), **`CIT-01`** (L64: `53.0439s`, +1.56σ, 17,927) |

- **Cross-config latency anomalies `[CONFIRMED]`:**
  - Largest `WV - NV` latency jumps: `CMP-02` (L21/L22: `+22.30s`), `CIT-02` (L66/L67: `+21.47s`), `ADV-02` (L81/L82: `+19.97s`), `SEC-05` (L15/L16: `+18.26s`), `ARC-03` (L39/L40: `+17.24s`).
  - Negative `WV - NV` deltas (`WV` faster than `NV` despite +1 LLM call): `CNF-01` (L48: `28.6762s` -> L49: `26.4015s`, `-2.27s`) and `ADV-04` (L87: `34.3844s` -> L88: `33.2790s`, `-1.11s`).
- **Root-cause attribution:**
  - `[CONFIRMED]` `researcher.py:62-65` executes all subtask Tavily queries **synchronously in a nested `for` loop** (up to `4 subtasks × 3 queries = 12` serial HTTP requests per multi-agent run vs. 1 in `SA`).
  - `[UNCONFIRMED]` The exact split between Tavily HTTP latency, Gemini generation time, and API jitter on individual outliers (`SEC-05`, `CIT-02`, `CMP-02`, `CNF-01`) cannot be proven from v1 because per-stage timings were not logged.

---

## 5. Prioritized Correction Plan

| Priority / Issue | Root Cause (`[CONFIRMED]` / `[UNCONFIRMED]`) | Proposed Fix | Expected Impact | Required Unit Tests |
| :--- | :--- | :--- | :--- | :--- |
| **P0 — Token & Call Accounting** (`+27.13` illusion; provider vs. heuristic not separated; hardcoded `api_calls`; no retrieval count) | `[CONFIRMED]` `metrics.py:83-113` uses config/loop-blind multipliers; `evaluator.py:86-102,135-137` bills stub `VerificationResult`; `evaluator.py:93,105,120` hardcodes `api_calls`; `usage_metadata` unused. | Capture real Gemini `usage_metadata` via `get_usage_metadata_callback()` + `on_llm_end` counter in `evaluator.py`; add `token_source` (`"provider"` \| `"estimated"`), separate `provider_*_tokens` vs `estimated_*_tokens` (never mixed in aggregation), log actual `llm_api_calls`, `search_api_calls`, `retrieved_evidence_count`, and raw `contradictions` in v2 JSONL; make fallback estimator config-aware and loop-aware. | Strictly separates real provider tokens from estimates, reveals true verification token cost, and lets v2 separate retrieval absence from verifier misses. | (1) Mock `AIMessage(usage_metadata=...)` test verifying `token_source="provider"` & exact provider counts; (2) mock-LLM fallback test verifying `token_source="estimated"`, `provider_*=None`, and `SA < NV < WV`; (3) actual `llm_api_calls`, `search_api_calls`, `retrieved_evidence_count`, and `contradictions` persistence tests; (4) aggregation never mixes provider & estimated tokens. |
| **P0 — Verification Metric Double-Counting & Unverified Config Leakage** | `[CONFIRMED]` `metrics.py:167-172` double-counts demoted claims in `len(verified_claims) + len(unsupported_claims)`; `evaluator.py:86-102` fabricates stub `VerificationResult` for `SA`/`NV`. | Deduplicate unsupported claims in `compute_unsupported_claim_rate` so `factual_support + unsupported_claim_rate == 1.0` when all claims are in `verified_claims`; pass `verification=None` to metrics for `SA`/`NV` so verification-only metrics (`factual_support`, `unsupported_claim_rate`, `contradiction_detected`, `verification_precision`, `verification_recall`) are `None` on unverified configs; render `None` as `N/A` in summary table. | Eliminates `0.80 + 0.1667 != 1.0` bug and removes misleading `1.00` factual support / precision scores on unverified baselines. | (1) Assert `factual_support + unsupported_claim_rate == 1.0` on demoted claims (fixing `test_evaluation.py:156`); (2) assert `SA` and `NV` emit `None` for all verification-only metrics; (3) assert `aggregate_run_metrics` returns `None` (not `0.0`) when all runs in a config are `None`. |
| **P0 — Bi-Encoder Polarity Blindness** (oracle ceiling `0.7500`) | `[CONFIRMED]` `metrics.py:223-237` + `run_benchmark.py:114` use raw `bge-small-en-v1.5` cosine `>= 0.72` independently on `supported_gt` and `negative_gt`; 15/30 GT pairs collide (`>= 0.72`). | Make `compute_verification_precision_recall` polarity-aware & contrastive: assign each predicted claim by best-match polarity margin (`sim_neg > sim_pos + margin` when matching `negative_gt`) plus a lexical negation/antonym polarity guard preventing true claims from matching negated false claims. | Raises offline oracle precision from `0.7500` to `1.0000` while preserving `fp=1` detection when actual false/negative claims are predicted. | (1) Offline oracle test across all 30 `benchmark_dataset.json` items asserting `precision == 1.0` and `recall == 1.0`; (2) adversarial negative-claim test asserting predicting `negative_gt` yields `fp == 1` (`precision == 0.0`); (3) explicit paraphrased negation-pair tests. |
| **P0 — 0% Contradiction Detection** (`CNF-01`–`CNF-05`) | `[CONFIRMED]` `schemas/evidence.py:40` has no field description; `verifier.py:22` is a 1-line instruction; `verifier.py:38-42` omits titles/dates; `evaluator.py:141` checks only `len(contradictions) > 0`. `[UNCONFIRMED]` Whether Tavily returned conflicting snippets or Researcher hedged them. | Add rich `Field(description=...)` to `VerificationResult.contradictions` explicitly covering empirical disagreements, competing study findings, and conflicting benchmark conclusions; sharpen `VERIFIER_SYSTEM_PROMPT` and include `title` & `published_date` in `_format_audit_input`; persist `retrieved_evidence_count` and raw `contradictions` in v2 JSONL. | Equips Gemini JSON-schema output and Verifier audit instructions to surface study disagreements and makes future v2 runs diagnosable for retrieval vs. verifier gaps. | (1) Schema test asserting `VerificationResult.model_json_schema()` includes clear `contradictions` guidance; (2) prompt test asserting `VERIFIER_SYSTEM_PROMPT` and `_format_audit_input` include conflict criteria, titles, and dates; (3) end-to-end evaluator test confirming `contradictions` list is persisted in checkpoint JSONL. |
| **P1 — Unexercised Retry Loop & Cross-Config Variance** (`0/30` retries; `ADV-03`/`ARC-02`) | `[CONFIRMED]` `retries=0` across all 30 `WV` runs despite `< 1.0` coverage on `CNF-04`/`CIT-04`/`ADV-03`; `NV` and `WV` run independent live searches. `[UNCONFIRMED]` Exact planner query divergence. | Follow-up phase: add programmatic sufficiency guard when `missing_topics` is non-empty and optional `--shared-retrieval` cache in `evaluator.py` for controlled `NV` vs. `WV` ablations. | Exercises bounded retries when gaps exist and removes search variance from `NV` vs. `WV` comparisons. | Sufficiency guard test and shared-search cache test (scheduled after P0 fixes). |
| **P2 — Sequential Retrieval Latency** (`56.09s` max) | `[CONFIRMED]` `researcher.py:62-65` executes up to 12 Tavily calls serially. `[UNCONFIRMED]` Exact search vs. LLM share on outliers. | Follow-up phase: parallelize subtask searches with bounded `ThreadPoolExecutor` and log per-stage latencies. | Reduces multi-agent latency and isolates search vs. LLM tail outliers. | Deterministic parallel deduplication and partial-error resilience tests (scheduled after P0 fixes). |


---

## Conflicting Evidence Benchmark V2

**Diagnostic Scope:** Read-only inspection of the v2 `conflicting_research_evidence` subset (`5 questions × 3 configs = 15 runs`):
- `docs/benchmark_v2_runs.csv` (L1–L16, 15 data rows)
- `docs/benchmark_v2_summary.json` (L1–L92)
- `docs/benchmark_v2_checkpoint.jsonl` (L1–L15)

**Data Integrity Check `[CONFIRMED]`:** All 15 rows in `docs/benchmark_v2_runs.csv` match `docs/benchmark_v2_checkpoint.jsonl` 1:1, and `aggregate_run_metrics(v2_checkpoint) == docs/benchmark_v2_summary.json` identically. Neither v1 nor v2 datasets were modified, and no live API calls were made.

---

### V2.1 Exact Five Question IDs and Per-Configuration Results

The five evaluated questions are **`CNF-01`, `CNF-02`, `CNF-03`, `CNF-04`, `CNF-05`** (`category = conflicting_research_evidence`, `expects_contradiction = True`).

| QID | Config | CSV Line | Done | Cit | Cov | Sup | Unsup | Contr | Prec / Rec | Lat (s) | Token Src | Prov (In/Out/Tot) | Est (In/Out/Tot) | LLM / Search | Ev Cnt | Outcome / Stage |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | --: | :-: | --: | --: | :-: | :-: | :--- |
| `CNF-01` | `single_agent` | L2 | **True** | 1.0 | 1.0 | — | — | — | — | 12.37 | `provider` | 2,422 / 1,342 / **3,764** | 1,631 / 746 / 2,377 | 2 / 1 | 4 | Completed |
| `CNF-01` | `multi_agent_no_verification` | L3 | **True** | 1.0 | 1.0 | — | — | — | — | 28.00 | `provider` | 5,892 / 1,498 / **7,390** | 5,101 / 1,098 / 6,199 | 3 / 4 | 16 | Completed |
| `CNF-01` | `multi_agent_with_verification` | L4 | **True** | 1.0 | 1.0 | 1.0 | 0.0 | **True** | 1.0 / 1.0 | 48.11 | `provider` | 15,016 / 3,745 / **18,761** | 14,439 / 2,640 / 17,079 | 4 / 6 | 21 | Completed (**1 contradiction**) |
| `CNF-02` | `single_agent` | L5 | **True** | 1.0 | 0.75 | — | — | — | — | 14.51 | `provider` | 2,040 / 1,463 / **3,503** | 1,417 / 1,010 / 2,427 | 2 / 1 | 4 | Completed |
| `CNF-02` | `multi_agent_no_verification` | L6 | False | 0.0 | 0.0 | — | — | — | — | 56.90 | `estimated` | — | 0 / 0 / 0 | 0* / 6 | 0 | **429** at Researcher |
| `CNF-02` | `multi_agent_with_verification` | L7 | False | 0.0 | 0.0 | 0.0 | 0.0 | False | 0.0 / 0.0 | 37.22 | `estimated` | — | 87 / 420 / 507 | 0 / 0 | 0 | **429** at Planner |
| `CNF-03` | `single_agent` | L8 | False | 0.0 | 0.0 | — | — | — | — | 40.74 | `estimated` | — | 0 / 0 / 0 | 0 / 1 | 0 | **429** at Researcher |
| `CNF-03` | `multi_agent_no_verification` | L9 | False | 0.0 | 0.0 | — | — | — | — | 95.77 | `estimated` | — | 0 / 0 / 0 | 0* / 6 | 0 | **429** at Writer |
| `CNF-03` | `multi_agent_with_verification` | L10 | False | 0.0 | 0.0 | 0.0 | 0.0 | False | 0.0 / 0.0 | 36.43 | `estimated` | — | 112 / 427 / 539 | 0 / 0 | 0 | **429** at Planner |
| `CNF-04` | `single_agent` | L11 | False | 0.0 | 0.0 | — | — | — | — | 40.33 | `estimated` | — | 0 / 0 / 0 | 0 / 1 | 0 | **429** at Researcher |
| `CNF-04` | `multi_agent_no_verification` | L12 | False | 0.0 | 0.0 | — | — | — | — | 36.60 | `estimated` | — | 0 / 0 / 0 | 0 / 0 | 0 | **429** at Planner |
| `CNF-04` | `multi_agent_with_verification` | L13 | False | 0.0 | 0.0 | 0.0 | 0.0 | False | 0.0 / 0.0 | 37.12 | `estimated` | — | 101 / 424 / 525 | 0 / 0 | 0 | **429** at Planner |
| `CNF-05` | `single_agent` | L14 | False | 0.0 | 0.0 | — | — | — | — | 39.50 | `estimated` | — | 0 / 0 / 0 | 0 / 1 | 0 | **429** at Researcher |
| `CNF-05` | `multi_agent_no_verification` | L15 | False | 0.0 | 0.0 | — | — | — | — | 37.28 | `estimated` | — | 0 / 0 / 0 | 0 / 0 | 0 | **429** at Planner |
| `CNF-05` | `multi_agent_with_verification` | L16 | False | 0.0 | 0.0 | 0.0 | 0.0 | False | 0.0 / 0.0 | 64.19 | `provider` | 119 / 359 / **478** | 783 / 766 / 1,549 | 1 / 6 | 0 | **429** at Researcher |

*`—` indicates `None`/`null` in JSONL. `0*` marks runs where upstream Gemini calls succeeded before a downstream exception raised into `_error_run` (`evaluator.py:213-223`), which dropped `telemetry_cb.llm_calls` and `usage_cb`.*

---

### V2.2 Per-Failure Exception, Error Message, and Stage Breakdown (`11 / 15` Failed Runs)

**Confirmed Upstream Failure (`[CONFIRMED]`):** Every single one of the 11 failed runs encountered the **exact same Gemini API Free-Tier daily quota exhaustion error**:
- **HTTP Status / Error Code:** `429 RESOURCE_EXHAUSTED` on model `gemini-3.5-flash-lite`
- **Exact Quota Metric & Limit:** `quotaMetric: generativelanguage.googleapis.com/generate_content_free_tier_requests`, `quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier`, `quotaValue: 500` (*"Generate content requests per day limit exceeded on Free Tier"*).
- **Retry-After Countdown:** Monotonically decreased from `retryDelay: 71578s` (`19h52m58s`) on `CNF-02` `NV` (L6) down to `71093s` (`19h44m53s`) on `CNF-05` `WV` (L16), spanning ~8 minutes of wall-clock benchmark execution.

| QID | Config | CSV / JSONL Line | Outer Exception / Error Prefix | Exact Failing Stage & Code Path | Completed Upstream Steps Before Failure |
| :--- | :--- | :-: | :--- | :--- | :--- |
| `CNF-02` | `multi_agent_no_verification` | L6 / L5 | `RuntimeError: Research agent failed during synthesis: ... 429 RESOURCE_EXHAUSTED` | **Researcher LLM synthesis** (`researcher.py:96-98`) | Planner LLM succeeded + `6` Tavily searches ran (`search_api_calls=6`). |
| `CNF-02` | `multi_agent_with_verification` | L7 / L6 | `Planner error: Planner agent failed to generate a plan: ... 429 RESOURCE_EXHAUSTED` | **Planner node** (`planner.py:50-52`, caught in `nodes.py:47-48`) | None (`search_api_calls=0`). Routed to `writer_node` error fallback (`workflow.py:13-14`, `nodes.py:92-100`). |
| `CNF-03` | `single_agent` | L8 / L7 | `RuntimeError: Research agent failed during synthesis: ... 429 RESOURCE_EXHAUSTED` | **Researcher LLM synthesis** (`researcher.py:96-98`) | `1` Tavily search ran (`search_api_calls=1`). |
| `CNF-03` | `multi_agent_no_verification` | L9 / L8 | `RuntimeError: Report writer agent failed: ... 429 RESOURCE_EXHAUSTED` | **Report Writer LLM** (`writer.py:81-83`) | Planner LLM + `6` Tavily searches + Researcher LLM all succeeded before Writer hit 429 (`latency=95.77s`). |
| `CNF-03` | `multi_agent_with_verification` | L10 / L9 | `Planner error: Planner agent failed to generate a plan: ... 429 RESOURCE_EXHAUSTED` | **Planner node** (`planner.py:50-52`, `nodes.py:47-48`) | None (`search_api_calls=0`). |
| `CNF-04` | `single_agent` | L11 / L10 | `RuntimeError: Research agent failed during synthesis: ... 429 RESOURCE_EXHAUSTED` | **Researcher LLM synthesis** (`researcher.py:96-98`) | `1` Tavily search ran (`search_api_calls=1`). |
| `CNF-04` | `multi_agent_no_verification` | L12 / L11 | `RuntimeError: Planner agent failed to generate a plan: ... 429 RESOURCE_EXHAUSTED` | **Planner** (`planner.py:50-52`) | None (`search_api_calls=0`). |
| `CNF-04` | `multi_agent_with_verification` | L13 / L12 | `Planner error: Planner agent failed to generate a plan: ... 429 RESOURCE_EXHAUSTED` | **Planner node** (`planner.py:50-52`, `nodes.py:47-48`) | None (`search_api_calls=0`). |
| `CNF-05` | `single_agent` | L14 / L13 | `RuntimeError: Research agent failed during synthesis: ... 429 RESOURCE_EXHAUSTED` | **Researcher LLM synthesis** (`researcher.py:96-98`) | `1` Tavily search ran (`search_api_calls=1`). |
| `CNF-05` | `multi_agent_no_verification` | L15 / L14 | `RuntimeError: Planner agent failed to generate a plan: ... 429 RESOURCE_EXHAUSTED` | **Planner** (`planner.py:50-52`) | None (`search_api_calls=0`). |
| `CNF-05` | `multi_agent_with_verification` | L16 / L15 | `Researcher error: Research agent failed during synthesis: ... 429 RESOURCE_EXHAUSTED` | **Researcher node** (`researcher.py:96-98`, caught in `nodes.py:75-76`) | Planner LLM succeeded (`llm_api_calls=1`, `478` provider tokens) + `6` Tavily searches ran (`search_api_calls=6`). |

- **Latency on Failed Runs (`[CONFIRMED]` observation / `[UNCONFIRMED]` SDK backoff detail):** Even immediate Planner failures with `0` searches took `36.43s`–`37.28s` (`CNF-02 WV` L7, `CNF-03 WV` L10, `CNF-04 NV/WV` L12/L13, `CNF-05 NV` L15), and `single_agent` Researcher failures took `39.50s`–`40.74s` (L8, L11, L14). `[UNCONFIRMED]` This ~36–40s floor is consistent with `langchain-google-genai` / `google-genai` automatic retry backoff on HTTP 429 before raising, though exact SDK retry attempts were not logged.

---

### V2.3 Why Multi-Agent Configurations Have Only 20% Completion

- **`[CONFIRMED]` Daily Quota Exhaustion + Execution Order:**
  - `run_checkpointed_benchmark` (`evaluator.py:322-330`) runs questions sequentially `CNF-01 -> CNF-05`, and within each question runs `single_agent -> multi_agent_no_verification -> multi_agent_with_verification`.
  - Runs 1–3 (`CNF-01` `SA`/`NV`/`WV`) completed cleanly (`2 + 3 + 4 = 9` LLM calls).
  - Run 4 (`CNF-02` `SA`) completed cleanly (`+2` LLM calls; cumulative `11` calls in v2).
  - Run 5 (`CNF-02` `NV`) exhausted the project's **500 requests/day** Gemini Free Tier quota (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`) during Researcher synthesis, immediately after Planner succeeded.
  - Because `multi_agent_no_verification` (3 sequential LLM calls) and `multi_agent_with_verification` (4 sequential LLM calls) require more consecutive successful calls per question and ran **after** `single_agent` on `CNF-02`, both completed only **`CNF-01`** (`1 / 5 = 20%`, `docs/benchmark_v2_summary.json:34, 64`), whereas `single_agent` completed **`CNF-01` and `CNF-02`** (`2 / 5 = 40%`, `docs/benchmark_v2_summary.json:4`).
- **`[UNCONFIRMED]` Why occasional single calls slipped through after the cap:** On `CNF-02 NV` (Planner), `CNF-03 NV` (Planner + Researcher), and `CNF-05 WV` (Planner), individual Gemini requests occasionally succeeded before a subsequent request returned 429. This is consistent with distributed/sliding quota accounting on Gemini's global endpoint, but cannot be proven from local logs (`[UNCONFIRMED]`).

---

### V2.4 Root Cause of Low Citation Accuracy & Coverage: Workflow Failures vs. Retrieval vs. Evaluation

1. **Primary Cause — External Quota-Induced Workflow Failures (`[CONFIRMED]`):**
   - Across **all 4 completed runs**, `citation_accuracy` was **100% (`1.0`)** (`CNF-01 SA=1.0`, `CNF-01 NV=1.0`, `CNF-01 WV=1.0`, `CNF-02 SA=1.0`), and `evidence_coverage` was **100% (`1.0`)** on all 3 `CNF-01` runs and **75% (`0.75`)** on `CNF-02 SA`.
   - All `0.0` scores (11/15 runs) came exclusively from 429-aborted runs (`task_completed = False`, `retrieved_evidence_count = 0`).
2. **Secondary Cause — Evaluation Aggregation Includes Failed Runs as `0.0` (`[CONFIRMED]`):**
   - `aggregate_run_metrics` (`metrics.py:371-456`) computes `citation_accuracy`, `evidence_coverage`, `factual_support`, `contradiction_detection_rate`, `verification_precision`, and `verification_recall` across **all `n = 5` rows**, including failed runs recorded as `0.0`/`False`.
   - Consequently, `1` perfect run (`1.0`) + `4` quota-failed runs (`0.0`) averages to **`0.20`** in `docs/benchmark_v2_summary.json:35, 37, 65, 67, 69, 72, 73, 74`—conflating API quota outages with model/agent quality.
3. **NOT a Retrieval Problem (`[CONFIRMED]`):**
   - Tavily search succeeded whenever reached: `CNF-01` retrieved `4` (`SA`), `16` (`NV`), and `21` (`WV`) unique sources; `CNF-02 SA` retrieved `4`; and failed runs where Tavily executed before the 429 error still logged `search_api_calls = 1` (`CNF-03/04/05 SA`) and `search_api_calls = 6` (`CNF-02/03 NV`, `CNF-05 WV`). Their `retrieved_evidence_count = 0` occurred solely because `run_research` raised before returning `ResearchFindings`.
   - The only genuine coverage gap on a completed run was `CNF-02 SA` (`0.75` from 4 sources, `docs/benchmark_v2_runs.csv:5`).

---

### V2.5 Trace of the One Question Where Contradiction Detection Succeeded (`CNF-01` `WV`)

- **Exact Record (`docs/benchmark_v2_runs.csv:4`, `docs/benchmark_v2_checkpoint.jsonl:3`):**
  - `sample_id = CNF-01`, `config_name = multi_agent_with_verification`, `task_completed = True`, `citation_accuracy = 1.0`, `evidence_coverage = 1.0`, `factual_support = 1.0`, `unsupported_claim_rate = 0.0`, **`contradiction_detected = True`**, `verification_precision = 1.0`, `verification_recall = 1.0`, `llm_api_calls = 4`, `search_api_calls = 6`, `retrieved_evidence_count = 21`, `latency_seconds = 48.1097`, `provider_total_tokens = 18,761`.
  - **Logged contradiction (`docs/benchmark_v2_checkpoint.jsonl:3`):**
    > *"Some studies and frameworks (e.g., ORCH on MMLU-Pro and GSM8K, and Collabnix reviews) report that multi-agent decomposition-and-merge or collaboration mechanisms can substantially improve accuracy and outperform single-agent setups. Conversely, recent controlled evaluations (such as Tran & Kiela / Stanford research) show that single-agent systems match or outperform multi-agent setups when thinking token budgets and computation are strictly equalized."*
- **What Happened Differently:**
  1. **Compared to v2 `CNF-02`–`CNF-05` (`[CONFIRMED]`):** `CNF-01` was the **only** question where `multi_agent_with_verification` reached the Verifier (`1 / 1 = 100%` contradiction detection among completed verified runs; `CNF-02`–`CNF-05` aborted at Planner or Researcher due to HTTP 429).
  2. **Compared to v1 `CNF-01` `WV` (`docs/benchmark_runs.csv:49`, where `contradiction_detected = False`):**
     - `[CONFIRMED]` All three v2 contradiction upgrades were active: `VerificationResult.contradictions` schema description (`schemas/evidence.py:40-49`), sharpened `VERIFIER_SYSTEM_PROMPT` (`verifier.py:22-26`), and titles/dates in `_format_audit_input` (`verifier.py:42-46`). The Verifier's output explicitly named both conflicting study groups and benchmarks as instructed.
     - `[CONFIRMED]` `CNF-01` `WV` retrieved `21` deduplicated sources across `6` queries (vs. `16` across `4` queries in `CNF-01 NV` and `4` across `1` query in `CNF-01 SA`), providing broad cross-study evidence.
     - `[UNCONFIRMED]` Because v1 did not log `retrieved_evidence_count` or raw snippets, we cannot confirm whether v1 `CNF-01` retrieved the same opposing papers (ORCH vs. Tran & Kiela / Stanford) and failed to flag them, or retrieved a narrower/different evidence set.

---

### V2.6 Provider Tokens vs. Estimated Tokens Across All Three Configurations

#### A. Run-Level Comparison on All Provider-Backed Runs (`5 / 15` runs)

| QID | Config | CSV Line | Done | LLM Calls | Ev Cnt | Provider In / Out / Total | Heuristic Est In / Out / Total | Est / Prov | Delta (`Prov - Est`) |
| :--- | :--- | :-: | :-: | :-: | :-: | --: | --: | :-: | --: |
| `CNF-01` | `single_agent` | L2 | True | 2 | 4 | 2,422 / 1,342 / **3,764** | 1,631 / 746 / 2,377 | 63.2% | +1,387 |
| `CNF-02` | `single_agent` | L5 | True | 2 | 4 | 2,040 / 1,463 / **3,503** | 1,417 / 1,010 / 2,427 | 69.3% | +1,076 |
| `CNF-01` | `multi_agent_no_verification` | L3 | True | 3 | 16 | 5,892 / 1,498 / **7,390** | 5,101 / 1,098 / 6,199 | 83.9% | +1,191 |
| `CNF-01` | `multi_agent_with_verification` | L4 | True | 4 | 21 | 15,016 / 3,745 / **18,761** | 14,439 / 2,640 / 17,079 | 91.0% | +1,682 |
| `CNF-05` | `multi_agent_with_verification` | L16 | **False** | 1 | 0 | 119 / 359 / **478** | 783 / 766 / 1,549 | 324.1% | -1,071 |

#### B. Key Token Accounting Findings (`[CONFIRMED]`)
1. **Real Verification Token Overhead Validated (`CNF-01`):** Actual provider usage rose monotonically: **`3,764`** (`SA`, 2 calls, 4 sources) -> **`7,390`** (`NV`, 3 calls, 16 sources) -> **`18,761`** (`WV`, 4 calls, 21 sources) — **`+11,371` provider tokens (`2.54×`)** for `WV` over `NV`, confirming v1's `+27.13` estimated-token delta was purely a formula artifact.
2. **Consistent `+1,076` to `+1,682` Under-Estimation by Heuristic on Completed Runs:** Even with the config-aware heuristic (`metrics.py:114-163`), real provider totals exceed heuristic totals by ~1.1k–1.7k tokens (`+9.8%` to `+58.4%`) because the heuristic omits system prompts, XML tags, URLs, JSON schemas, and any Gemini thinking/reasoning tokens (`[CONFIRMED]` that `metrics.py:114-163` omits prompts/schemas; `[UNCONFIRMED]` exact share of Gemini `thoughts_token_count` since `output_token_details` was not persisted).
3. **Three Newly Surfaced Error-Path Telemetry Quirks (`[CONFIRMED]` — do not fix until approved):**
   - **Partial-failure pollution of `avg_provider_tokens` (`docs/benchmark_v2_summary.json:78-80`):** Because `CNF-05 WV` (L16) caught its Researcher 429 inside `nodes.py:75-76` instead of raising out of `run_research_workflow`, its 1-call Planner usage (`478` tokens) was averaged with completed `CNF-01 WV` (`18,761` tokens), distorting `avg_provider_tokens` to **`(18,761 + 478) / 2 = 9,619.5`** (`std = 12,928.03`).
   - **Dropped provider tokens on `except Exception` failures (`evaluator.py:213-223`):** On `CNF-02 NV` (L6, Planner succeeded) and `CNF-03 NV` (L9, Planner + Researcher succeeded), raising out of the `with _capture_llm_telemetry()` block caused `_error_run` to drop `usage_cb` and `telemetry_cb.llm_calls`, logging `token_source="estimated"`, `llm_api_calls=0`, and `estimated_tokens=0`.
   - **Phantom heuristic tokens on 0-LLM-call `WV` Planner failures (`docs/benchmark_v2_runs.csv:7, 10, 13`; `docs/benchmark_v2_summary.json:81-83`):** When `planner_node` fails, `_route_after_planner` (`workflow.py:13-14`) routes to `writer_node` (`nodes.py:92-100`), which generates a synthetic error `FinalReport` containing the full 429 JSON error string in `report.limitations`. `evaluator.py:227-236` then feeds that error report into `estimate_workflow_tokens`, reporting `507`, `539`, and `525` estimated tokens (`avg_estimated_tokens = 523.67`) despite **`llm_api_calls = 0`**.

---

### V2.7 Provenance Proof: Are Provider Tokens Real Gemini `usage_metadata`?

**`[CONFIRMED: YES]` — Provider token values come directly from actual Gemini API `usage_metadata`, not estimates.** Four independent pieces of evidence confirm this:
1. **Direct code path (`evaluator.py:86-94, 121-141, 239-250`):** `token_source="provider"` and `provider_*_tokens` are populated exclusively from `langchain_core.callbacks.get_usage_metadata_callback()` / `_LLMTelemetryCallback.on_llm_end` reading `AIMessage.usage_metadata`.
2. **Distinct values from heuristic columns on every single provider row:** e.g., `CNF-01 SA` (`3,764` provider vs. `2,377` estimated), `CNF-01 NV` (`7,390` vs. `6,199`), `CNF-01 WV` (`18,761` vs. `17,079`), `CNF-02 SA` (`3,503` vs. `2,427`).
3. **1:1 correspondence with `llm_api_calls`:** Every row with `token_source="provider"` has `llm_api_calls >= 1` (`2, 3, 4, 2, 1`), while every row with `llm_api_calls == 0` has `token_source="estimated"` and `provider_*_tokens = null`.
4. **Single-call signature on `CNF-05 WV` (L16):** `119` prompt / `359` output / `478` total tokens on `llm_api_calls = 1` matches a single real Gemini Planner call (`PLANNER_SYSTEM_PROMPT` + query ≈ 119 tokens; structured JSON plan ≈ 359 tokens), completely distinct from the heuristic (`783 / 766 / 1,549`).

---

### V2.8 Comparison with Original v1 Benchmark (`CNF-01`–`CNF-05` Subset)

Comparing v2 (`docs/benchmark_v2_runs.csv:2-16`) against the identical 5-question `conflicting_research_evidence` subset of v1 (`docs/benchmark_runs.csv:47-61`) without modifying either dataset:

#### A. Subset Aggregate Comparison (`n = 5` per config)

| Config | Metric Scope | Comp | Cit Acc | Cov | Factual Support | Contr Det | Ver Prec / Rec | Mean Lat (s) | Tokens (v1 Est vs. v2 Prov) | API Errors |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | --: | --: | :-: |
| `single_agent` | **v1** (`CNF-01..05`, n=5) | 1.00 | 1.00 | 0.9500 | 1.00* | 0.00* | 0.80 / 1.00* | 10.12 | 4,438.6 est | 0 |
| `single_agent` | **v2** (all n=5 / completed n=2) | 0.40 | 0.40 / **1.00** | 0.35 / **0.875** | `null` | `null` | `null` / `null` | 29.49 / **13.44** | **3,633.5** prov (n=2) | **3** |
| `multi_agent_no_verification` | **v1** (`CNF-01..05`, n=5) | 1.00 | 1.00 | 0.9500 | 1.00* | 0.00* | 0.90 / 1.00* | 29.32 | 16,094.2 est | 0 |
| `multi_agent_no_verification` | **v2** (all n=5 / completed n=1) | 0.20 | 0.20 / **1.00** | 0.20 / **1.00** | `null` | `null` | `null` / `null` | 50.91 / **28.00** | **7,390.0** prov (n=1) | **4** |
| `multi_agent_with_verification` | **v1** (`CNF-01..05`, n=5) | 1.00 | 1.00 | 0.9500 | 0.9600 | **0.00** | 0.90 / 1.00 | 34.74 | 15,550.6 est | 0 |
| `multi_agent_with_verification` | **v2** (all n=5 / completed n=1) | 0.20 | 0.20 / **1.00** | 0.20 / **1.00** | 0.20 / **1.00** | 0.20 / **1.00** | 0.20 / **1.00** | 44.61 / **48.11** | **18,761.0** prov (completed n=1)** | **4** |

*\*v1 unverified configs reported synthetic stub metrics. **v2 `summary.json` reports `9,619.5` across `provider_token_runs = 2` (completed `CNF-01` `18,761` + failed `CNF-05` `478`).*

#### B. Direct Head-to-Head on `CNF-01` (Only Question Completed by All 3 Configs in Both v1 and v2)

| Config | v1 (`docs/benchmark_runs.csv:47-49`) | v2 (`docs/benchmark_v2_runs.csv:2-4`) | Key Delta (`[CONFIRMED]`) |
| :--- | :--- | :--- | :--- |
| `single_agent` | `cov=1.0`, `prec=0.5*`, `contr=False*`, `lat=9.51s`, `est_tok=4,563` | `cov=1.0`, `prec=null`, `contr=null`, `lat=12.37s`, `prov_tok=3,764` (`est=2,377`), `ev=4` | Stub metrics removed; true provider tokens captured (`3,764`). |
| `multi_agent_no_verification` | `cov=1.0`, `prec=1.0*`, `contr=False*`, `lat=28.68s`, `est_tok=14,104` | `cov=1.0`, `prec=null`, `contr=null`, `lat=28.00s`, `prov_tok=7,390` (`est=6,199`), `ev=16` | Stub metrics removed; eliminated v1's fake verifier billing (`14,104 -> 7,390` real tokens). |
| `multi_agent_with_verification` | `cov=1.0`, `prec=1.0`, **`contr=False`**, `lat=26.40s`, `est_tok=11,920` | `cov=1.0`, `prec=1.0`, **`contr=True`**, `lat=48.11s`, `prov_tok=18,761` (`est=17,079`), `ev=21` | **Contradiction detection flipped `False -> True`** with named opposing studies; real provider tokens (`18,761`) accurately exceed `NV` (`7,390`) instead of v1's inverted `11,920 < 14,104`. |

**Summary Takeaway:** Every v2 engineering fix worked as intended on the completed runs—real Gemini `usage_metadata` was captured (`token_source="provider"`), unverified configs cleanly emitted `null` for verification metrics, `retrieved_evidence_count` and raw `contradictions` were logged, and **`CNF-01` `WV` achieved `100%` contradiction detection** (`False -> True` vs. v1). However, because the v2 run hit Gemini Free Tier's 500 req/day quota (`429 RESOURCE_EXHAUSTED`) on run #5 (`CNF-02 NV`), **11/15 runs failed**, and three secondary telemetry/aggregation edge cases on failed runs were exposed (failed runs diluting quality averages to `0.20`, `CNF-05 WV` partial failure diluting `avg_provider_tokens` to `9,619.5`, and synthetic error reports generating `523.67` phantom estimated tokens on 0-call Planner failures).

---

## Evaluation Metric Specification & V2 Re-Aggregation Audit

This section documents the corrected evaluation metric definitions implemented in `src/research_assistant/evaluation/metrics.py` and `src/research_assistant/evaluation/evaluator.py`, along with the offline re-aggregation of the full 90-run v2 benchmark (`docs/benchmark_v2_runs.csv` -> `docs/benchmark_v2_summary.json`).

### 1. Metric Reference Table

| Metric (Summary Key) | Backward-Compatible Alias | What It Measures | Numerator / Denominator | Applicable Configurations | Known Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `task_completion_rate` | — | Fraction of runs that produced a non-empty `FinalReport.executive_summary` with `error is None`. | Completed runs / Total runs (`n`). | All 3 configs | Structural completion check; does not grade prose quality. |
| `citation_validity` | `citation_accuracy` (retained in CSV, checkpoint, and summary JSON) | URL-grounding validity: whether cited URLs originate from retrieved evidence. | Report citations whose normalized URL matches a `findings.evidence` URL / Total `report.citations` (`0.0` if citations or evidence are empty). | All 3 configs | Verifies URL provenance (non-hallucinated URLs) **only**. Does **not** perform semantic entailment or verify that the cited source actually supports the adjacent claim text. |
| `evidence_coverage` | — | Lexical topic coverage across retrieved evidence. | `expected_topics` found via case-insensitive substring match in concatenated evidence titles + snippets / `len(expected_topics)` (`1.0` if no expected topics, `0.0` if no evidence). | All 3 configs | Pure lexical substring matching; insensitive to synonyms, semantic depth, factual accuracy, or whether the final report actually synthesizes the topic. |
| `factual_support` | — | Fraction of unique audited claims marked supported by the Verification Agent. | Unique normalized claims marked `supported=True` (and not listed in `unsupported_claims`) / Total unique normalized claims across `verified_claims ∪ unsupported_claims` (`0.0` when empty). | `multi_agent_with_verification` only (`null` on unverified configs) | Reflects the Verification Agent's internal grounding audit rather than an independent human judge. |
| `unsupported_claim_rate` | — | Fraction of unique audited claims marked unsupported or demoted. | Unique normalized claims marked `supported=False` or listed in `unsupported_claims` / Total unique normalized claims across `verified_claims ∪ unsupported_claims` (`0.0` when empty). | `multi_agent_with_verification` only (`null` on unverified configs) | Shares the exact same deduplicated denominator as `factual_support` so `factual_support + unsupported_claim_rate == 1.0` on any non-empty claim set (previously `compute_factual_support` used `len(verified_claims)` without deduplication or extra `unsupported_claims`). |
| `contradiction_precision` | — | Binary contradiction classification precision across positive and negative benchmark questions. | `TP / (TP + FP)` (`0.0` when `evaluated > 0` and `TP + FP == 0`; `null` when `evaluated == 0`). | `multi_agent_with_verification` only (`null` on unverified configs) | Evaluated against question-level `expects_contradiction` ground truth (`5` positive, `25` negative); genuine conflicts surfaced on web sources for `expects_contradiction=False` questions are counted as FPs under the binary dataset label. |
| `contradiction_recall` | `contradiction_detection_rate` (recall on valid positive runs) | Binary contradiction classification recall (sensitivity) on `expects_contradiction=True` questions. | `TP / (TP + FN)` (`0.0` when `evaluated > 0` and `TP + FN == 0`; `null` when `evaluated == 0`). | `multi_agent_with_verification` only (`null` on unverified configs) | Small positive sample (`n = 5` questions: `CNF-01`–`CNF-05`). |
| `contradiction_f1` | — | Harmonic mean of `contradiction_precision` and `contradiction_recall`. | `2 * TP / (2 * TP + FP + FN)` (`0.0` when `evaluated > 0` and `2*TP + FP + FN == 0`; `null` when `evaluated == 0`). | `multi_agent_with_verification` only (`null` on unverified configs) | Sensitive to class imbalance (`5` positive vs. `25` negative). |
| `contradiction_accuracy` | — | Overall binary contradiction classification accuracy across valid runs. | `(TP + TN) / (TP + FP + TN + FN)` (`null` when `evaluated == 0`). | `multi_agent_with_verification` only (`null` on unverified configs) | Dominated by negative-class prevalence (`25 / 30 = 83.3%` baseline for always predicting `False`). |
| `contradiction_tp`, `contradiction_fp`, `contradiction_tn`, `contradiction_fn`, `contradiction_evaluated`, `contradiction_excluded` | — | Confusion-matrix counts and validity accounting for contradiction classification. | Exact counts over valid verification-enabled records; `contradiction_excluded` counts failed/incomplete/missing-prediction records. | `multi_agent_with_verification` only (`null` on unverified configs) | Per-question `contradiction_detected`, `expects_contradiction`, and raw `contradictions` strings remain preserved in CSV/JSONL. |
| `verification_precision` | — | Claim-level precision of `supported=True` verified claims matched 1-to-1 against independent `labeled_claims`. | `TP_claims / (TP_claims + FP_claims)` where `TP_claims` matches `label="supported"` and `FP_claims` matches `label ∈ {"unsupported", "contradictory"}` (`0.0` if denominator is 0; `null` if no `labeled_claims`). | `multi_agent_with_verification` only (`null` on unverified configs) | Diagnostic granularity: 2 labeled claims per question; unlabeled extra claims are not graded as FPs. Uses deduplicated predictions + polarity-aware greedy 1-to-1 max-similarity matching. |
| `verification_recall` | — | Claim-level recall of `label="supported"` ground-truth claims matched 1-to-1 by predicted supported claims. | `TP_claims / len(supported_gt)` (`0.0` if no predicted supported claims; `null` if no `labeled_claims`). | `multi_agent_with_verification` only (`null` on unverified configs) | One predicted claim can match at most one ground-truth claim (preventing multi-match recall inflation). |

### 2. Contradiction Detection vs. Claim Verification

These two metric families measure distinct behaviors and are never combined:
- **Contradiction classification (`contradiction_*`)** is a **question-level binary classification task** over all valid runs of `multi_agent_with_verification`, comparing `expects_contradiction` (ground truth: `5` positive `CNF-01`–`CNF-05`, `25` negative) against `contradiction_detected` (prediction: `len(verification.contradictions) > 0`).
- **Claim verification (`verification_precision`, `verification_recall`)** is a **claim-level matching task** comparing `verified_claims` marked `supported=True` against each sample's independent `labeled_claims` using polarity-aware, greedy 1-to-1 max-similarity matching.

### 3. Handling Failed and Missing Records

- **During execution (`evaluator.py`):** Failed runs (`_error_run` or workflow states where `error is not None` or `verification is None`) record `contradiction_detected = None`, `factual_support = None`, `unsupported_claim_rate = None`, `verification_precision = None`, and `verification_recall = None` instead of fabricating `False` or `0.0`.
- **During aggregation (`compute_contradiction_metrics` / `aggregate_run_metrics`):** Any verification-enabled record with `error is not None`, `task_completed is False`, `contradiction_detected is None`, or `expects_contradiction is None` is **excluded** from TP/FP/TN/FN and counted in `contradiction_excluded`. Missing predictions are never counted as true negatives (`TN`).
- **Unverified configurations (`single_agent`, `multi_agent_no_verification`):** Excluded from contradiction classification; all `contradiction_*` and `verification_*` summary fields are emitted as `null`.

### 4. Offline V2 Re-Aggregation (`docs/benchmark_v2_runs.csv` -> `docs/benchmark_v2_summary.json`)

Re-aggregating the existing 90-run v2 CSV (`30` completed runs per configuration, `0` API errors, `0` excluded records) offline without modifying `docs/benchmark_v2_runs.csv` or v1 files yields the following verified confusion matrix for `multi_agent_with_verification`:

- **True Positives (`TP = 2`):** `CNF-01` (L49), `CNF-02` (L52)
- **False Negatives (`FN = 3`):** `CNF-03` (L55), `CNF-04` (L58), `CNF-05` (L61)
- **False Positives (`FP = 3`):** `CMP-03` (L25), `CMP-05` (L31), `CIT-04` (L73)
- **True Negatives (`TN = 22`):** Remaining 22 negative questions
- **Derived Metrics (`evaluated = 30`, `excluded = 0`):**
  - `contradiction_precision = 2 / 5 = 0.4000` (`40.0%`)
  - `contradiction_recall = 2 / 5 = 0.4000` (`40.0%`, matching backward-compatible `contradiction_detection_rate = 0.4`)
  - `contradiction_f1 = 4 / 10 = 0.4000` (`40.0%`)
  - `contradiction_accuracy = 24 / 30 = 0.8000` (`80.0%`)
