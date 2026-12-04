from pathlib import Path
from typing import Any

import numpy as np
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from research_assistant.agents.researcher import _SynthesizedClaims
from research_assistant.evaluation.evaluator import (
    evaluate_dataset,
    export_runs_csv,
    load_checkpoint,
    load_runs_csv,
    run_checkpointed_benchmark,
)
from research_assistant.evaluation.metrics import (
    EvalSample,
    LabeledClaim,
    RunMetrics,
    aggregate_run_metrics,
    compute_citation_accuracy,
    compute_citation_validity,
    compute_contradiction_metrics,
    compute_evidence_coverage,
    compute_factual_support,
    compute_p95,
    compute_unsupported_claim_rate,
    compute_verification_precision_recall,
    estimate_workflow_tokens,
    load_benchmark_dataset,
)
from research_assistant.schemas.evidence import Claim, SourceEvidence, VerificationResult
from research_assistant.schemas.research import (
    Citation,
    FinalReport,
    ResearchFindings,
    ResearchPlan,
    ResearchTask,
)


class FakeStructured:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def invoke(self, messages: list[Any]) -> Any:
        return self._payload


class FakeEvalLLM:
    def with_structured_output(self, schema: Any) -> FakeStructured:
        if schema is ResearchPlan:
            return FakeStructured(
                ResearchPlan(
                    original_query="Agentic AI security",
                    subtasks=[
                        ResearchTask(
                            task_id="T1",
                            question="What is prompt injection?",
                            search_queries=["prompt injection", "tool misuse"],
                        )
                    ],
                )
            )
        if schema is _SynthesizedClaims:
            return FakeStructured(
                _SynthesizedClaims(
                    summary="Prompt injection and tool misuse are primary risks.",
                    key_claims=[
                        Claim(
                            statement="Prompt injection hijacks agent instructions.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                )
            )
        if schema is VerificationResult:
            return FakeStructured(
                VerificationResult(
                    is_sufficient=True,
                    confidence=0.9,
                    verified_claims=[
                        Claim(
                            statement="Prompt injection hijacks agent instructions.",
                            source_urls=["https://owasp.org/llm"],
                            supported=True,
                        )
                    ],
                    contradictions=["Sources disagree on optimal defense overhead."],
                )
            )
        if schema is FinalReport:
            return FakeStructured(
                FinalReport(
                    title="Agentic AI Security",
                    executive_summary="Prompt injection is a core risk [1].",
                    sections=["## Overview\nDetails [1]."],
                    citations=[
                        Citation(index=1, title="OWASP LLM", url="https://owasp.org/llm")
                    ],
                )
            )
        raise ValueError(f"Unexpected schema: {schema}")


def test_benchmark_dataset_has_30_questions_across_6_categories() -> None:
    dataset = load_benchmark_dataset()
    assert len(dataset) == 30
    categories = {sample.category for sample in dataset}
    assert len(categories) == 6
    for cat in categories:
        assert sum(1 for s in dataset if s.category == cat) == 5
    for sample in dataset:
        assert sample.id
        assert len(sample.reference_findings) >= 1
        assert len(sample.labeled_claims) >= 2


def test_metric_helpers_and_ground_truth_verification() -> None:
    findings = ResearchFindings(
        evidence=[
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet="Prompt injection and tool misuse are critical risks.",
            )
        ]
    )
    report = FinalReport(
        title="Test",
        executive_summary="Summary",
        citations=[
            Citation(index=1, title="OWASP", url="https://owasp.org/llm"),
            Citation(index=2, title="Fake", url="https://bad.example.com"),
        ],
    )
    verification = VerificationResult(
        is_sufficient=True,
        confidence=0.8,
        verified_claims=[
            Claim(
                statement="Prompt injection hijacks agent instructions.",
                source_urls=["https://owasp.org/llm"],
                supported=True,
            ),
            Claim(statement="Unsupported claim", source_urls=[], supported=False),
        ],
        unsupported_claims=["Unsupported claim"],
    )
    labeled = [
        LabeledClaim(
            statement="Prompt injection hijacks agent instructions.",
            label="supported",
        ),
        LabeledClaim(
            statement="Agents are immune to prompt injection.",
            label="unsupported",
        ),
    ]

    assert compute_citation_accuracy(report, findings) == 0.5
    assert compute_evidence_coverage(["prompt injection", "missing"], findings) == 0.5
    support = compute_factual_support(verification)
    unsup = compute_unsupported_claim_rate(verification)
    assert support == 0.5
    assert unsup == 0.5
    assert support + unsup == 1.0
    prec, rec = compute_verification_precision_recall(labeled, verification)
    assert prec == 1.0
    assert rec == 1.0
    assert compute_p95([1.0, 2.0, 3.0, 4.0, 10.0]) == 10.0


def test_unsupported_claim_rate_deduplicates_and_counts_extra_claims() -> None:
    verification = VerificationResult(
        is_sufficient=False,
        confidence=0.4,
        verified_claims=[
            Claim(statement="Claim A", source_urls=["https://a.org"], supported=True),
            Claim(statement="Claim B", source_urls=[], supported=False),
        ],
        unsupported_claims=["Claim B", "claim b", "Claim C"],
    )
    # 3 unique claims total: A (supported), B (demoted + listed), C (extra unsupported)
    support = compute_factual_support(verification)
    unsup = compute_unsupported_claim_rate(verification)
    assert support == round(1 / 3, 4)
    assert unsup == round(2 / 3, 4)
    assert round(support + unsup, 4) == 1.0


def test_evaluate_dataset_compares_all_three_configs() -> None:
    samples = [
        EvalSample(
            id="DEV-01",
            query="Agentic AI security",
            expected_topics=["prompt injection", "tool misuse"],
            expects_contradiction=True,
            labeled_claims=[
                LabeledClaim(
                    statement="Prompt injection hijacks agent instructions.",
                    label="supported",
                )
            ],
        )
    ]

    def fake_search(query: str) -> list[SourceEvidence]:
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet=f"Prompt injection and tool misuse in {query}.",
            )
        ]

    summary = evaluate_dataset(samples, search_fn=fake_search, llm=FakeEvalLLM())

    assert set(summary.keys()) == {
        "single_agent",
        "multi_agent_no_verification",
        "multi_agent_with_verification",
    }
    mv = summary["multi_agent_with_verification"]
    assert mv["task_completion_rate"] == 1.0
    assert mv["citation_accuracy"] == 1.0
    assert mv["citation_validity"] == 1.0
    assert mv["contradiction_detection_rate"] == 1.0
    assert mv["contradiction_precision"] == 1.0
    assert mv["contradiction_recall"] == 1.0
    assert mv["contradiction_f1"] == 1.0
    assert mv["contradiction_accuracy"] == 1.0
    assert mv["contradiction_tp"] == 1.0
    assert mv["contradiction_excluded"] == 0.0
    assert mv["verification_precision"] == 1.0
    assert mv["verification_recall"] == 1.0
    assert mv["avg_estimated_tokens"] is not None and mv["avg_estimated_tokens"] > 0
    assert mv["avg_provider_tokens"] is None

    # Unverified configs must report None for verification-only metrics
    for unverified in ("single_agent", "multi_agent_no_verification"):
        cfg = summary[unverified]
        assert cfg["factual_support"] is None
        assert cfg["unsupported_claim_rate"] is None
        assert cfg["contradiction_detection_rate"] is None
        assert cfg["contradiction_precision"] is None
        assert cfg["contradiction_recall"] is None
        assert cfg["contradiction_f1"] is None
        assert cfg["contradiction_accuracy"] is None
        assert cfg["contradiction_tp"] is None
        assert cfg["contradiction_excluded"] is None
        assert cfg["verification_precision"] is None
        assert cfg["verification_recall"] is None


class _FakeUsageChatModel(BaseChatModel):
    """Minimal LangChain chat model emitting provider usage_metadata for offline tests."""

    @property
    def _llm_type(self) -> str:
        return "fake-usage-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(
            content="ok",
            response_metadata={"model_name": "gemini-3.5-flash-lite"},
            usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        payload = FakeEvalLLM().with_structured_output(schema).invoke([])

        def _call(messages: list[Any]) -> Any:
            self.invoke(messages)
            return payload

        return RunnableLambda(_call)


def test_provider_usage_metadata_capture_and_strict_separation() -> None:
    sample = EvalSample(
        id="PROV-01",
        query="Agentic AI security",
        expected_topics=["prompt injection", "tool misuse"],
        expects_contradiction=True,
        labeled_claims=[
            LabeledClaim(
                statement="Prompt injection hijacks agent instructions.",
                label="supported",
            )
        ],
    )

    def fake_search(query: str) -> list[SourceEvidence]:
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet=f"Prompt injection and tool misuse in {query}.",
            )
        ]

    runs, summary = run_checkpointed_benchmark(
        samples=[sample],
        search_fn=fake_search,
        llm=_FakeUsageChatModel(),
    )
    by_cfg = {r.config_name: r for r in runs}

    assert by_cfg["single_agent"].token_source == "provider"
    assert by_cfg["single_agent"].llm_api_calls == 2
    assert by_cfg["single_agent"].search_api_calls == 1
    assert by_cfg["single_agent"].provider_total_tokens == 330

    assert by_cfg["multi_agent_no_verification"].token_source == "provider"
    assert by_cfg["multi_agent_no_verification"].llm_api_calls == 3
    assert by_cfg["multi_agent_no_verification"].search_api_calls == 2
    assert by_cfg["multi_agent_no_verification"].provider_total_tokens == 495

    assert by_cfg["multi_agent_with_verification"].token_source == "provider"
    assert by_cfg["multi_agent_with_verification"].llm_api_calls == 4
    assert by_cfg["multi_agent_with_verification"].search_api_calls == 2
    assert by_cfg["multi_agent_with_verification"].provider_total_tokens == 660
    assert by_cfg["multi_agent_with_verification"].retrieved_evidence_count == 1
    assert by_cfg["multi_agent_with_verification"].contradictions == [
        "Sources disagree on optimal defense overhead."
    ]

    # Provider runs must never leak into estimated token averages
    assert summary["multi_agent_with_verification"]["provider_token_runs"] == 1.0
    assert summary["multi_agent_with_verification"]["avg_provider_tokens"] == 660.0
    assert summary["multi_agent_with_verification"]["estimated_token_runs"] == 0.0
    assert summary["multi_agent_with_verification"]["avg_estimated_tokens"] is None

    # Mixed provider + estimated runs stay strictly separated in aggregation
    mixed = [
        by_cfg["multi_agent_with_verification"],
        RunMetrics(
            config_name="multi_agent_with_verification",
            sample_id="EST-01",
            task_completed=True,
            citation_accuracy=1.0,
            evidence_coverage=1.0,
            latency_seconds=1.0,
            token_source="estimated",
            estimated_tokens=9000,
        ),
    ]
    mixed_summary = aggregate_run_metrics(mixed)["multi_agent_with_verification"]
    assert mixed_summary["provider_token_runs"] == 1.0
    assert mixed_summary["avg_provider_tokens"] == 660.0
    assert mixed_summary["estimated_token_runs"] == 1.0
    assert mixed_summary["avg_estimated_tokens"] == 9000.0


def test_config_aware_token_estimate_ordering_and_loops() -> None:
    plan = ResearchPlan(
        original_query="Hybrid RAG",
        subtasks=[
            ResearchTask(task_id="T1", question="Compare FAISS and BM25", search_queries=["FAISS"])
        ],
    )
    findings = ResearchFindings(
        evidence=[
            SourceEvidence(
                url="https://example.org/rag",
                title="Hybrid RAG",
                snippet="FAISS and BM25 complement each other in retrieval pipelines. " * 20,
            )
        ],
        key_claims=[
            Claim(
                statement="FAISS handles dense semantic search.",
                source_urls=["https://example.org/rag"],
                supported=True,
            )
        ],
    )
    verification = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=findings.key_claims,
        feedback="All claims verified.",
    )
    sa_tok = sum(
        estimate_workflow_tokens("Hybrid RAG", plan, findings, None, "Report body", "single_agent")
    )
    nv_tok = sum(
        estimate_workflow_tokens(
            "Hybrid RAG", plan, findings, None, "Report body", "multi_agent_no_verification"
        )
    )
    wv1_tok = sum(
        estimate_workflow_tokens(
            "Hybrid RAG",
            plan,
            findings,
            verification,
            "Report body",
            "multi_agent_with_verification",
            loops=1,
        )
    )
    wv2_tok = sum(
        estimate_workflow_tokens(
            "Hybrid RAG",
            plan,
            findings,
            verification,
            "Report body",
            "multi_agent_with_verification",
            loops=2,
        )
    )
    assert sa_tok < nv_tok < wv1_tok < wv2_tok


def test_polarity_aware_semantic_matching_offline_oracle_and_negations() -> None:
    dataset = load_benchmark_dataset()

    # Deterministic polarity-blind embedder: maps pos and neg of the same topic to cos ~= 0.85,
    # reproducing the exact bge-small-en-v1.5 collision behavior offline with zero network calls.
    for sample in dataset:
        pos_stmt = sample.labeled_claims[0].statement
        neg_stmt = sample.labeled_claims[1].statement

        def _polarity_blind_embed(
            texts: list[str],
            p: str = pos_stmt,
            n: str = neg_stmt,
        ) -> np.ndarray:
            vecs = []
            for t in texts:
                if t == p:
                    vecs.append([0.92, 0.39, 0.0])
                elif t == n:
                    vecs.append([0.92, -0.15, 0.36])  # cos(p, n) ~= 0.788 >= 0.72!
                else:
                    vecs.append([0.0, 0.0, 1.0])
            return np.asarray(vecs, dtype=np.float32)

        oracle_ver = VerificationResult(
            is_sufficient=True,
            confidence=1.0,
            verified_claims=[Claim(statement=pos_stmt, supported=True)],
        )
        prec, rec = compute_verification_precision_recall(
            sample.labeled_claims,
            oracle_ver,
            use_semantic=True,
            embed_fn=_polarity_blind_embed,
        )
        assert (prec, rec) == (1.0, 1.0), f"Oracle failed on {sample.id}: {(prec, rec)}"

        false_ver = VerificationResult(
            is_sufficient=True,
            confidence=1.0,
            verified_claims=[Claim(statement=neg_stmt, supported=True)],
        )
        f_prec, f_rec = compute_verification_precision_recall(
            sample.labeled_claims,
            false_ver,
            use_semantic=True,
            embed_fn=_polarity_blind_embed,
        )
        assert (f_prec, f_rec) == (0.0, 0.0), (
            f"False claim missed on {sample.id}: {(f_prec, f_rec)}"
        )

    # Explicit paraphrased negation & antonym tests (even when neg cosine slightly exceeds pos)
    labeled_cmp = [
        LabeledClaim(
            statement=(
                "RRF fuses rankings without extra neural inference whereas "
                "cross-encoders improve precision at higher latency."
            ),
            label="supported",
        ),
        LabeledClaim(
            statement="Cross-encoder rerankers are always faster than RRF.",
            label="unsupported",
        ),
    ]
    paraphrase_ver = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=[
            Claim(statement="Cross-encoder rerankers are slower than RRF.", supported=True)
        ],
    )

    def _high_neg_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "slower" in t:
                vecs.append([0.89, 0.45, 0.0])
            elif "faster" in t:
                vecs.append([0.90, 0.43, 0.0])  # cos ~= 0.999 with "slower"!
            else:
                vecs.append([0.86, 0.51, 0.0])
        return np.asarray(vecs, dtype=np.float32)

    p_prec, p_rec = compute_verification_precision_recall(
        labeled_cmp,
        paraphrase_ver,
        use_semantic=True,
        embed_fn=_high_neg_embed,
    )
    assert p_prec == 1.0
    assert p_rec == 1.0


def test_checkpoint_resume_and_csv_export(tmp_path: Path) -> None:
    samples = [
        EvalSample(id="R-01", query="Agentic AI security", expected_topics=["prompt injection"]),
        EvalSample(id="R-02", query="Hybrid RAG", expected_topics=["prompt injection"]),
    ]
    call_counter = {"count": 0}

    def counting_search(query: str) -> list[SourceEvidence]:
        call_counter["count"] += 1
        return [
            SourceEvidence(
                url="https://owasp.org/llm",
                title="OWASP LLM",
                snippet="Prompt injection overview.",
            )
        ]

    ckpt = tmp_path / "ckpt.jsonl"
    csv_out = tmp_path / "runs.csv"

    runs1, _ = run_checkpointed_benchmark(
        samples=[samples[0]],
        search_fn=counting_search,
        llm=FakeEvalLLM(),
        checkpoint_path=ckpt,
        resume=False,
    )
    assert len(runs1) == 3
    calls_after_first = call_counter["count"]

    runs2, summary2 = run_checkpointed_benchmark(
        samples=samples,
        search_fn=counting_search,
        llm=FakeEvalLLM(),
        checkpoint_path=ckpt,
        resume=True,
    )
    assert len(runs2) == 6
    assert call_counter["count"] == calls_after_first * 2
    assert summary2["single_agent"]["sample_size"] == 2.0

    export_runs_csv(runs2, csv_out)
    assert csv_out.exists()
    csv_text = csv_out.read_text(encoding="utf-8")
    assert "R-01" in csv_text
    assert "token_source" in csv_text
    assert "retrieved_evidence_count" in csv_text

    reloaded = load_checkpoint(ckpt)
    assert len(reloaded) == 6
    wv_reloaded = [r for r in reloaded if r.config_name == "multi_agent_with_verification"]
    assert all(r.retrieved_evidence_count == 1 for r in wv_reloaded)
    assert all(r.llm_api_calls == 4 for r in wv_reloaded)
    assert all(r.search_api_calls == 2 for r in wv_reloaded)
    assert all(
        r.contradictions == ["Sources disagree on optimal defense overhead."]
        for r in wv_reloaded
    )


def test_evaluate_dataset_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        evaluate_dataset([], search_fn=lambda _: [], llm=FakeEvalLLM())


def _make_run(
    *,
    config_name: str = "multi_agent_with_verification",
    sample_id: str = "Q-01",
    task_completed: bool = True,
    expects_contradiction: bool = False,
    contradiction_detected: bool | None = False,
    error: str | None = None,
) -> RunMetrics:
    return RunMetrics(
        config_name=config_name,
        sample_id=sample_id,
        task_completed=task_completed,
        citation_accuracy=1.0,
        evidence_coverage=1.0,
        expects_contradiction=expects_contradiction,
        contradiction_detected=contradiction_detected,
        latency_seconds=1.0,
        error=error,
    )


def test_contradiction_classification_single_outcomes() -> None:
    # Correct positive detection (TP)
    tp_res = compute_contradiction_metrics(
        [_make_run(expects_contradiction=True, contradiction_detected=True)]
    )
    assert tp_res["tp"] == 1
    assert tp_res["fp"] == 0 and tp_res["tn"] == 0 and tp_res["fn"] == 0
    assert tp_res["evaluated"] == 1 and tp_res["excluded"] == 0
    assert tp_res["contradiction_precision"] == 1.0
    assert tp_res["contradiction_recall"] == 1.0
    assert tp_res["contradiction_f1"] == 1.0
    assert tp_res["contradiction_accuracy"] == 1.0

    # Missed contradiction (FN)
    fn_res = compute_contradiction_metrics(
        [_make_run(expects_contradiction=True, contradiction_detected=False)]
    )
    assert fn_res["fn"] == 1
    assert fn_res["contradiction_precision"] == 0.0
    assert fn_res["contradiction_recall"] == 0.0
    assert fn_res["contradiction_f1"] == 0.0
    assert fn_res["contradiction_accuracy"] == 0.0

    # False-positive contradiction (FP)
    fp_res = compute_contradiction_metrics(
        [_make_run(expects_contradiction=False, contradiction_detected=True)]
    )
    assert fp_res["fp"] == 1
    assert fp_res["contradiction_precision"] == 0.0
    assert fp_res["contradiction_recall"] == 0.0
    assert fp_res["contradiction_f1"] == 0.0
    assert fp_res["contradiction_accuracy"] == 0.0

    # Correct negative classification (TN)
    tn_res = compute_contradiction_metrics(
        [_make_run(expects_contradiction=False, contradiction_detected=False)]
    )
    assert tn_res["tn"] == 1
    assert tn_res["evaluated"] == 1
    assert tn_res["contradiction_accuracy"] == 1.0
    assert tn_res["contradiction_precision"] == 0.0
    assert tn_res["contradiction_recall"] == 0.0
    assert tn_res["contradiction_f1"] == 0.0


def test_contradiction_classification_missing_failed_and_empty() -> None:
    # Missing prediction must NOT be treated as a true negative
    missing_res = compute_contradiction_metrics(
        [_make_run(expects_contradiction=False, contradiction_detected=None)]
    )
    assert missing_res["tn"] == 0
    assert missing_res["evaluated"] == 0
    assert missing_res["excluded"] == 1
    assert missing_res["contradiction_precision"] is None
    assert missing_res["contradiction_recall"] is None
    assert missing_res["contradiction_f1"] is None
    assert missing_res["contradiction_accuracy"] is None

    # Failed benchmark records (task_completed=False or error set) are excluded even if False
    failed_runs = [
        _make_run(
            sample_id="F-01",
            task_completed=False,
            expects_contradiction=False,
            contradiction_detected=False,
            error="429 RESOURCE_EXHAUSTED",
        ),
        _make_run(
            sample_id="F-02",
            task_completed=False,
            expects_contradiction=True,
            contradiction_detected=False,
            error=None,
        ),
        _make_run(
            sample_id="F-03",
            task_completed=True,
            expects_contradiction=False,
            contradiction_detected=False,
            error="Planner error",
        ),
    ]
    failed_res = compute_contradiction_metrics(failed_runs)
    assert failed_res["evaluated"] == 0
    assert failed_res["excluded"] == 3
    assert failed_res["tn"] == 0 and failed_res["fn"] == 0
    assert failed_res["contradiction_accuracy"] is None

    # Empty dataset
    empty_res = compute_contradiction_metrics([])
    assert empty_res["evaluated"] == 0
    assert empty_res["excluded"] == 0
    assert empty_res["contradiction_precision"] is None
    assert empty_res["contradiction_recall"] is None
    assert empty_res["contradiction_f1"] is None
    assert empty_res["contradiction_accuracy"] is None


def test_contradiction_classification_full_matrix_and_config_filtering() -> None:
    # Synthetic 30-run verification set (TP=2, FN=3, FP=2, TN=23) + 2 invalid + 2 unverified
    runs: list[RunMetrics] = []
    for i in range(2):
        runs.append(
            _make_run(sample_id=f"TP-{i}", expects_contradiction=True, contradiction_detected=True)
        )
    for i in range(3):
        runs.append(
            _make_run(sample_id=f"FN-{i}", expects_contradiction=True, contradiction_detected=False)
        )
    for i in range(2):
        runs.append(
            _make_run(sample_id=f"FP-{i}", expects_contradiction=False, contradiction_detected=True)
        )
    for i in range(23):
        runs.append(
            _make_run(
                sample_id=f"TN-{i}",
                expects_contradiction=False,
                contradiction_detected=False,
            )
        )
    # Two invalid records on verification-enabled config -> excluded
    runs.append(
        _make_run(
            sample_id="MISS-1",
            expects_contradiction=False,
            contradiction_detected=None,
        )
    )
    runs.append(
        _make_run(
            sample_id="ERR-1",
            task_completed=False,
            expects_contradiction=True,
            contradiction_detected=False,
            error="API timeout",
        )
    )
    # Non-verified configs must be ignored by contradiction classification
    runs.append(
        _make_run(
            config_name="single_agent",
            sample_id="SA-1",
            expects_contradiction=False,
            contradiction_detected=False,
        )
    )
    runs.append(
        _make_run(
            config_name="multi_agent_no_verification",
            sample_id="NV-1",
            expects_contradiction=True,
            contradiction_detected=False,
        )
    )

    cm = compute_contradiction_metrics(runs)
    assert (cm["tp"], cm["fp"], cm["tn"], cm["fn"]) == (2, 2, 23, 3)
    assert cm["evaluated"] == 30
    assert cm["excluded"] == 2
    assert cm["contradiction_precision"] == 0.5
    assert cm["contradiction_recall"] == 0.4
    assert cm["contradiction_f1"] == 0.4444
    assert cm["contradiction_accuracy"] == 0.8333

    summary = aggregate_run_metrics(runs)
    wv = summary["multi_agent_with_verification"]
    assert wv["contradiction_precision"] == 0.5
    assert wv["contradiction_recall"] == 0.4
    assert wv["contradiction_f1"] == 0.4444
    assert wv["contradiction_accuracy"] == 0.8333
    assert wv["contradiction_detection_rate"] == 0.4
    assert wv["contradiction_evaluated"] == 30.0
    assert wv["contradiction_excluded"] == 2.0

    for unverified in ("single_agent", "multi_agent_no_verification"):
        assert summary[unverified]["contradiction_precision"] is None
        assert summary[unverified]["contradiction_recall"] is None
        assert summary[unverified]["contradiction_f1"] is None
        assert summary[unverified]["contradiction_accuracy"] is None


def test_claim_verification_supported_unsupported_contradictory_and_empty() -> None:
    labeled = [
        LabeledClaim(
            statement="Hybrid retrieval combines dense embeddings with BM25 lexical matching.",
            label="supported",
        ),
        LabeledClaim(
            statement="Hybrid retrieval eliminates all hallucination without verification.",
            label="unsupported",
        ),
        LabeledClaim(
            statement="Dense embeddings alone always outperform hybrid BM25 retrieval.",
            label="contradictory",
        ),
    ]

    # Empty ground-truth claims -> (None, None)
    assert compute_verification_precision_recall([], None) == (None, None)

    # Empty predicted claims / None verification -> (0.0, 0.0)
    assert compute_verification_precision_recall(labeled, None) == (0.0, 0.0)
    empty_ver = VerificationResult(is_sufficient=False, confidence=0.2, verified_claims=[])
    assert compute_verification_precision_recall(labeled, empty_ver) == (0.0, 0.0)

    # Correctly supported claim + demoted unsupported/contradictory claims (supported=False)
    good_ver = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=[
            Claim(
                statement="Hybrid retrieval combines dense embeddings with BM25 lexical matching.",
                supported=True,
            ),
            Claim(
                statement="Hybrid retrieval eliminates all hallucination without verification.",
                supported=False,
            ),
            Claim(
                statement="Dense embeddings alone always outperform hybrid BM25 retrieval.",
                supported=False,
            ),
        ],
    )
    assert compute_verification_precision_recall(labeled, good_ver) == (1.0, 1.0)

    # Unsupported claim mistakenly marked supported=True -> FP
    unsup_fp_ver = VerificationResult(
        is_sufficient=True,
        confidence=0.8,
        verified_claims=[
            Claim(
                statement="Hybrid retrieval eliminates all hallucination without verification.",
                supported=True,
            )
        ],
    )
    assert compute_verification_precision_recall(labeled, unsup_fp_ver) == (0.0, 0.0)

    # Contradictory claim mistakenly marked supported=True -> FP (not TP)
    contr_fp_ver = VerificationResult(
        is_sufficient=True,
        confidence=0.8,
        verified_claims=[
            Claim(
                statement="Hybrid retrieval combines dense embeddings with BM25 lexical matching.",
                supported=True,
            ),
            Claim(
                statement="Dense embeddings alone always outperform hybrid BM25 retrieval.",
                supported=True,
            ),
        ],
    )
    assert compute_verification_precision_recall(labeled, contr_fp_ver) == (0.5, 1.0)


def test_claim_verification_one_to_one_prevents_inflation_for_duplicates_and_similar_gt() -> None:
    similar_gt = [
        LabeledClaim(
            statement="Prompt injection hijacks agent instructions via untrusted web text.",
            label="supported",
        ),
        LabeledClaim(
            statement="Prompt injection hijacks agent instructions through untrusted PDF text.",
            label="supported",
        ),
    ]

    # Single predicted claim must match at most ONE of the two similar GT claims (lexical)
    single_pred = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=[
            Claim(
                statement="Prompt injection hijacks agent instructions via untrusted web text.",
                supported=True,
            )
        ],
    )
    prec_lex, rec_lex = compute_verification_precision_recall(
        similar_gt, single_pred, use_semantic=False
    )
    assert prec_lex == 1.0
    assert rec_lex == 0.5

    # Duplicate predicted claims must NOT inflate recall to 1.0 across two similar GT claims
    dup_pred = VerificationResult(
        is_sufficient=True,
        confidence=0.9,
        verified_claims=[
            Claim(
                statement="Prompt injection hijacks agent instructions via untrusted web text.",
                supported=True,
            ),
            Claim(
                statement="  prompt injection hijacks agent instructions via untrusted web text. ",
                supported=True,
            ),
        ],
    )
    prec_dup, rec_dup = compute_verification_precision_recall(
        similar_gt, dup_pred, use_semantic=False
    )
    assert prec_dup == 1.0
    assert rec_dup == 0.5

    # Semantic mode: single predicted claim similar to both GT claims still gets 1 match
    def _similar_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "web" in t:
                vecs.append([0.99, 0.14, 0.0])
            elif "PDF" in t:
                vecs.append([0.96, 0.28, 0.0])  # cos > 0.98 with web!
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)

    prec_sem, rec_sem = compute_verification_precision_recall(
        similar_gt,
        dup_pred,
        use_semantic=True,
        embed_fn=_similar_embed,
    )
    assert prec_sem == 1.0
    assert rec_sem == 0.5

    # Two distinct matching predicted claims CAN match both GT claims 1-to-1 -> recall 1.0
    two_distinct = VerificationResult(
        is_sufficient=True,
        confidence=0.95,
        verified_claims=[
            Claim(
                statement="Prompt injection hijacks agent instructions via untrusted web text.",
                supported=True,
            ),
            Claim(
                statement="Prompt injection hijacks agent instructions through untrusted PDF text.",
                supported=True,
            ),
        ],
    )
    assert compute_verification_precision_recall(
        similar_gt, two_distinct, use_semantic=True, embed_fn=_similar_embed
    ) == (1.0, 1.0)


def test_factual_support_and_unsupported_rate_consistency_and_edge_cases() -> None:
    # Empty claim population (None and empty lists)
    assert compute_factual_support(None) == 0.0
    assert compute_unsupported_claim_rate(None) == 0.0
    empty = VerificationResult(is_sufficient=False, confidence=0.0)
    assert compute_factual_support(empty) == 0.0
    assert compute_unsupported_claim_rate(empty) == 0.0

    # All claims supported (with duplicate supported claim deduplicated)
    all_sup = VerificationResult(
        is_sufficient=True,
        confidence=0.95,
        verified_claims=[
            Claim(statement="Claim A", supported=True),
            Claim(statement="claim   a", supported=True),
            Claim(statement="Claim B", supported=True),
        ],
    )
    assert compute_factual_support(all_sup) == 1.0
    assert compute_unsupported_claim_rate(all_sup) == 0.0

    # Duplicate unsupported claims across verified_claims and unsupported_claims
    dup_unsup = VerificationResult(
        is_sufficient=False,
        confidence=0.5,
        verified_claims=[
            Claim(statement="Supported claim", supported=True),
            Claim(statement="Unsupported claim", supported=False),
            Claim(statement="  unsupported   claim ", supported=False),
        ],
        unsupported_claims=["Unsupported claim", "UNSUPPORTED CLAIM"],
    )
    # Unique population: {"supported claim": True, "unsupported claim": False} -> 1/2 each
    assert compute_factual_support(dup_unsup) == 0.5
    assert compute_unsupported_claim_rate(dup_unsup) == 0.5


def test_citation_validity_alias_csv_roundtrip_and_cli_table(tmp_path: Path) -> None:
    findings = ResearchFindings(
        evidence=[
            SourceEvidence(
                url="https://example.org/source/",
                title="Source",
                snippet="Evidence text.",
            )
        ]
    )
    report = FinalReport(
        title="Report",
        executive_summary="Summary [1].",
        citations=[Citation(index=1, title="Source", url="https://example.org/source")],
    )
    assert compute_citation_validity(report, findings) == 1.0
    assert compute_citation_accuracy(report, findings) == 1.0

    run = RunMetrics(
        config_name="multi_agent_with_verification",
        sample_id="CV-01",
        task_completed=True,
        citation_validity=0.75,  # type: ignore[call-arg]
        evidence_coverage=1.0,
        expects_contradiction=True,
        contradiction_detected=True,
        contradictions=["Study A conflicts with Study B."],
        latency_seconds=2.5,
    )
    assert run.citation_accuracy == 0.75
    assert run.citation_validity == 0.75

    csv_path = tmp_path / "roundtrip.csv"
    export_runs_csv([run], csv_path)
    loaded = load_runs_csv(csv_path)
    assert len(loaded) == 1
    assert loaded[0].citation_validity == 0.75
    assert loaded[0].contradictions == ["Study A conflicts with Study B."]
    assert loaded[0].contradiction_detected is True

    summary = aggregate_run_metrics(loaded)
    assert summary["multi_agent_with_verification"]["citation_validity"] == 0.75
    assert summary["multi_agent_with_verification"]["citation_accuracy"] == 0.75

    # Confirm scripts/run_benchmark.py imports and formats separated contradiction/verification cols
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    table = mod.format_markdown_table(summary)
    assert "Cit Val" in table
    assert "Contr Prec" in table
    assert "Contr Rec" in table
    assert "Contr F1" in table
    assert "Contr Acc" in table
    assert "Ver Prec" in table
    assert "Ver Rec" in table


def test_failed_benchmark_run_emits_none_and_is_excluded_from_contradiction_metrics() -> None:
    sample = EvalSample(
        id="ERR-01",
        query="Conflicting studies",
        expects_contradiction=True,
    )

    class FailingLLM:
        def with_structured_output(self, schema: Any) -> Any:
            class _Raise:
                def invoke(self, messages: list[Any]) -> Any:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")

            return _Raise()

    runs, summary = run_checkpointed_benchmark(
        samples=[sample],
        search_fn=lambda _: [],
        llm=FailingLLM(),
    )
    wv_runs = [r for r in runs if r.config_name == "multi_agent_with_verification"]
    assert len(wv_runs) == 1
    assert wv_runs[0].task_completed is False
    assert wv_runs[0].error is not None
    assert wv_runs[0].contradiction_detected is None

    wv_summary = summary["multi_agent_with_verification"]
    assert wv_summary["contradiction_evaluated"] == 0.0
    assert wv_summary["contradiction_excluded"] == 1.0
    assert wv_summary["contradiction_precision"] is None
    assert wv_summary["contradiction_recall"] is None
    assert wv_summary["contradiction_f1"] is None
    assert wv_summary["contradiction_accuracy"] is None
