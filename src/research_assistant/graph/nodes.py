"""LangGraph node wrappers connecting the four specialized agents."""

from collections.abc import Callable
from typing import Any

from research_assistant.agents.planner import create_research_plan
from research_assistant.agents.researcher import SearchFn, deduplicate_evidence, run_research
from research_assistant.agents.verifier import verify_findings
from research_assistant.agents.writer import write_report
from research_assistant.graph.state import ResearchState
from research_assistant.schemas.research import (
    FinalReport,
    ResearchFindings,
    ResearchPlan,
    ResearchTask,
)

NodeFn = Callable[[ResearchState], dict[str, Any]]


def _build_retry_plan(plan: ResearchPlan, missing_topics: list[str], loop_num: int) -> ResearchPlan:
    """Create focused follow-up tasks for topics the Verifier marked as missing."""
    if not missing_topics:
        return plan
    retry_tasks = [
        ResearchTask(
            task_id=f"R{loop_num}_{idx}",
            question=topic,
            search_queries=[topic],
        )
        for idx, topic in enumerate(missing_topics, start=1)
    ]
    return ResearchPlan(
        original_query=plan.original_query,
        subtasks=retry_tasks,
        rationale=f"Follow-up search round {loop_num} for missing topics.",
    )


def build_nodes(search_fn: SearchFn, llm: Any | None = None) -> dict[str, NodeFn]:
    """Create LangGraph node callables with injected search and LLM dependencies."""

    def planner_node(state: ResearchState) -> dict[str, Any]:
        try:
            plan = create_research_plan(state["query"], llm=llm)
            return {"plan": plan, "error": None}
        except Exception as exc:
            return {"error": f"Planner error: {exc}"}

    def researcher_node(state: ResearchState) -> dict[str, Any]:
        if state.get("error"):
            return {}
        plan = state.get("plan")
        if plan is None:
            return {"error": "Researcher error: missing research plan."}

        current_loop = state.get("loop_count", 0)
        verification = state.get("verification")
        active_plan = plan
        if current_loop > 0 and verification is not None and verification.missing_topics:
            active_plan = _build_retry_plan(plan, verification.missing_topics, current_loop)

        try:
            new_findings = run_research(active_plan, search_fn=search_fn, llm=llm)
            prior = state.get("findings")
            if prior is not None and prior.evidence:
                merged_evidence = deduplicate_evidence([*prior.evidence, *new_findings.evidence])
                merged_claims = [*prior.key_claims, *new_findings.key_claims]
                new_findings = ResearchFindings(
                    summary=new_findings.summary or prior.summary,
                    evidence=merged_evidence,
                    key_claims=merged_claims,
                )
            return {"findings": new_findings, "loop_count": current_loop + 1}
        except Exception as exc:
            return {"error": f"Researcher error: {exc}", "loop_count": current_loop + 1}

    def verifier_node(state: ResearchState) -> dict[str, Any]:
        if state.get("error"):
            return {}
        plan = state.get("plan")
        findings = state.get("findings")
        if plan is None or findings is None:
            return {"error": "Verifier error: missing plan or findings."}

        try:
            verification = verify_findings(plan, findings, llm=llm)
            return {"verification": verification}
        except Exception as exc:
            return {"error": f"Verifier error: {exc}"}

    def writer_node(state: ResearchState) -> dict[str, Any]:
        if state.get("error"):
            return {
                "report": FinalReport(
                    title=f"Research Report: {state.get('query', 'Unknown')}",
                    executive_summary="The research workflow stopped due to an execution error.",
                    limitations=[str(state["error"])],
                )
            }

        plan = state.get("plan")
        findings = state.get("findings")
        verification = state.get("verification")
        if plan is None or findings is None or verification is None:
            return {
                "report": FinalReport(
                    title=f"Research Report: {state.get('query', 'Unknown')}",
                    executive_summary="Incomplete state prevented report generation.",
                    limitations=["Missing plan, findings, or verification results."],
                )
            }

        try:
            report = write_report(plan, findings, verification, llm=llm)
            return {"report": report}
        except Exception as exc:
            return {"error": f"Writer error: {exc}"}

    return {
        "planner": planner_node,
        "researcher": researcher_node,
        "verifier": verifier_node,
        "writer": writer_node,
    }
