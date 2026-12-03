"""Conditional routing functions for the LangGraph workflow."""

from typing import Literal

from research_assistant.graph.state import ResearchState


def route_after_verification(state: ResearchState) -> Literal["researcher", "writer"]:
    """Decide whether to gather more evidence or proceed to writing the report."""
    if state.get("error"):
        return "writer"

    loop_count = state.get("loop_count", 0)
    max_loops = state.get("max_loops", 2)
    verification = state.get("verification")

    if verification is not None and verification.is_sufficient:
        return "writer"

    if loop_count >= max_loops:
        return "writer"

    return "researcher"
