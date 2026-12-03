"""Compiled LangGraph workflow for the Multi-Agent Research Assistant."""

from typing import Any

from langgraph.graph import END, START, StateGraph

from research_assistant.agents.researcher import SearchFn
from research_assistant.graph.edges import route_after_verification
from research_assistant.graph.nodes import build_nodes
from research_assistant.graph.state import ResearchState, create_initial_state


def _route_after_planner(state: ResearchState) -> str:
    return "writer" if state.get("error") else "researcher"


def build_workflow(search_fn: SearchFn, llm: Any | None = None) -> Any:
    """Construct and compile the LangGraph StateGraph."""
    nodes = build_nodes(search_fn=search_fn, llm=llm)

    graph = StateGraph(ResearchState)
    graph.add_node("planner", nodes["planner"])
    graph.add_node("researcher", nodes["researcher"])
    graph.add_node("verifier", nodes["verifier"])
    graph.add_node("writer", nodes["writer"])

    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner",
        _route_after_planner,
        {"researcher": "researcher", "writer": "writer"},
    )
    graph.add_edge("researcher", "verifier")
    graph.add_conditional_edges(
        "verifier",
        route_after_verification,
        {"researcher": "researcher", "writer": "writer"},
    )
    graph.add_edge("writer", END)

    return graph.compile()


def run_research_workflow(
    query: str,
    search_fn: SearchFn,
    llm: Any | None = None,
    max_loops: int = 2,
) -> ResearchState:
    """Execute the full multi-agent research workflow for a query."""
    app = build_workflow(search_fn=search_fn, llm=llm)
    initial_state = create_initial_state(query=query, max_loops=max_loops)
    return app.invoke(initial_state)
