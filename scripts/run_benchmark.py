"""Run a live benchmark comparing single-agent and multi-agent configurations."""

import json
from pathlib import Path

from research_assistant.evaluation.evaluator import evaluate_dataset
from research_assistant.evaluation.metrics import EvalSample
from research_assistant.tools.web_search import make_tavily_search_fn

BENCHMARK_SAMPLES: list[EvalSample] = [
    EvalSample(
        query="What are the primary prompt injection risks in tool-using AI agents?",
        expected_topics=["prompt injection", "tool", "untrusted"],
    ),
    EvalSample(
        query="How do FAISS and BM25 complement each other in hybrid RAG retrieval?",
        expected_topics=["FAISS", "BM25", "semantic", "keyword"],
    ),
    EvalSample(
        query="What is LangGraph and how does it manage state in multi-agent workflows?",
        expected_topics=["LangGraph", "state", "nodes", "edges"],
    ),
    EvalSample(
        query="How does OWASP categorize security risks for LLM applications?",
        expected_topics=["OWASP", "prompt injection", "data"],
    ),
    EvalSample(
        query="What defenses mitigate indirect prompt injection in multi-agent systems?",
        expected_topics=["indirect", "sanitization", "verification"],
    ),
]


def format_markdown_table(summary: dict[str, dict[str, float]]) -> str:
    header = (
        "| Configuration | Task Completion | Citation Accuracy | Evidence Coverage "
        "| Factual Support | Avg Latency (s) | Avg Est. Tokens |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = []
    for name, metrics in summary.items():
        rows.append(
            f"| `{name}` "
            f"| {metrics['task_completion_rate']:.0%} "
            f"| {metrics['citation_accuracy']:.0%} "
            f"| {metrics['evidence_coverage']:.0%} "
            f"| {metrics['factual_support']:.0%} "
            f"| {metrics['avg_latency_seconds']:.2f} "
            f"| {metrics['avg_estimated_tokens']:.0f} |"
        )
    return "\n".join([header, *rows])


def main() -> None:
    print(f"Running live benchmark on {len(BENCHMARK_SAMPLES)} research queries...")
    search_fn = make_tavily_search_fn(max_results=4)
    summary = evaluate_dataset(BENCHMARK_SAMPLES, search_fn=search_fn)

    out_path = Path("docs/benchmark_results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Live Benchmark Results ===\n")
    print(format_markdown_table(summary))
    print(f"\nSaved raw results to {out_path}")


if __name__ == "__main__":
    main()
