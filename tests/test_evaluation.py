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
    run_checkpointed_benchmark,
)
from research_assistant.evaluation.metrics import (
    EvalSample,
    LabeledClaim,
    RunMetrics,
    aggregate_run_metrics,
    compute_citation_accuracy,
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
    assert compute_unsupported_claim_rate(verification) == round(2 / 3, 4)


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
    assert mv["contradiction_detection_rate"] == 1.0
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
