"""CLI runner for the 30-question Multi-Agent Research Assistant benchmark."""

import argparse
from pathlib import Path

from research_assistant.evaluation.evaluator import (
    export_runs_csv,
    run_checkpointed_benchmark,
    save_summary_json,
)
from research_assistant.evaluation.metrics import EvalSample, load_benchmark_dataset
from research_assistant.tools.web_search import make_tavily_search_fn


def select_samples(
    dataset: list[EvalSample],
    categories: list[str] | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
) -> list[EvalSample]:
    """Filter benchmark samples by category, explicit ID, and optional limit."""
    selected = dataset
    if categories:
        cat_set = {c.strip() for c in categories if c.strip()}
        selected = [s for s in selected if s.category in cat_set]
    if ids:
        id_set = {i.strip() for i in ids if i.strip()}
        selected = [s for s in selected if s.id in id_set]
    if limit is not None and limit > 0:
        selected = selected[:limit]
    return selected


def _fmt_pct(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "N/A"


def _fmt_int(value: float | None) -> str:
    return f"{value:.0f}" if value is not None else "N/A"


def format_markdown_table(summary: dict[str, dict[str, float | None]]) -> str:
    """Format aggregated benchmark metrics as a Markdown table."""
    header = (
        "| Config | n | Comp | Cit Val | Cov | Support | Unsup "
        "| Contr Prec | Contr Rec | Contr F1 | Contr Acc "
        "| Ver Prec | Ver Rec | Mean Lat (s) | P95 Lat (s) | Prov Tokens | Est Tokens "
        "| Cost ($) | Errs |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: "
        "| :---: | :---: | :---: | :---: "
        "| :---: | :---: | :---: | :---: | :---: | :---: "
        "| :---: | :---: |"
    )
    rows = []
    for name, m in summary.items():
        lat_mean = m["avg_latency_seconds"] or 0.0
        lat_std = m["std_latency_seconds"] or 0.0
        lat_p95 = m["p95_latency_seconds"] or 0.0
        cost = m["total_estimated_cost_usd"] or 0.0
        cit_val = m.get("citation_validity", m.get("citation_accuracy"))
        contr_rec = m.get("contradiction_recall", m.get("contradiction_detection_rate"))
        rows.append(
            f"| `{name}` "
            f"| {int(m['sample_size'] or 0)} "
            f"| {_fmt_pct(m['task_completion_rate'])} "
            f"| {_fmt_pct(cit_val)} "
            f"| {_fmt_pct(m['evidence_coverage'])} "
            f"| {_fmt_pct(m['factual_support'])} "
            f"| {_fmt_pct(m['unsupported_claim_rate'])} "
            f"| {_fmt_pct(m.get('contradiction_precision'))} "
            f"| {_fmt_pct(contr_rec)} "
            f"| {_fmt_pct(m.get('contradiction_f1'))} "
            f"| {_fmt_pct(m.get('contradiction_accuracy'))} "
            f"| {_fmt_pct(m['verification_precision'])} "
            f"| {_fmt_pct(m['verification_recall'])} "
            f"| {lat_mean:.2f}±{lat_std:.2f} "
            f"| {lat_p95:.2f} "
            f"| {_fmt_int(m.get('avg_provider_tokens'))} "
            f"| {_fmt_int(m.get('avg_estimated_tokens'))} "
            f"| {cost:.4f} "
            f"| {int(m['total_api_errors'] or 0)} |"
        )
    return "\n".join([header, *rows])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Multi-Agent Research Assistant benchmark with checkpoint/resume."
    )
    parser.add_argument("--categories", nargs="*", default=None, help="Filter by category names.")
    parser.add_argument("--ids", nargs="*", default=None, help="Filter by sample IDs.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of questions to run.")
    parser.add_argument("--runs", type=int, default=1, help="Number of repeated runs per question.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to pause between calls.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="docs/benchmark_v2_checkpoint.jsonl",
        help="Path to v2 JSONL checkpoint file.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint without re-running completed entries.",
    )
    parser.add_argument("--csv-out", type=str, default="docs/benchmark_v2_runs.csv")
    parser.add_argument("--summary-out", type=str, default="docs/benchmark_v2_summary.json")
    parser.add_argument("--input-rate", type=float, default=0.0, help="USD per 1M input tokens.")
    parser.add_argument("--output-rate", type=float, default=0.0, help="USD per 1M output tokens.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_benchmark_dataset()
    samples = select_samples(
        dataset, categories=args.categories, ids=args.ids, limit=args.limit
    )
    if not samples:
        raise SystemExit("No benchmark samples matched the provided filters.")

    print(
        f"Running benchmark on {len(samples)} questions x {args.runs} run(s) "
        f"(resume={args.resume}, checkpoint={args.checkpoint})..."
    )
    search_fn = make_tavily_search_fn(max_results=4)
    runs, summary = run_checkpointed_benchmark(
        samples=samples,
        search_fn=search_fn,
        num_runs=args.runs,
        checkpoint_path=Path(args.checkpoint),
        resume=args.resume,
        delay_seconds=args.delay,
        input_rate_per_1m=args.input_rate,
        output_rate_per_1m=args.output_rate,
        use_semantic_matching=True,
    )

    export_runs_csv(runs, args.csv_out)
    save_summary_json(summary, args.summary_out)

    print("\n=== Benchmark Summary ===\n")
    print(format_markdown_table(summary))
    print(f"\nSaved {len(runs)} per-run rows to {args.csv_out}")
    print(f"Saved summary statistics to {args.summary_out}")


if __name__ == "__main__":
    main()
