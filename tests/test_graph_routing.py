import pytest

from research_assistant.graph.edges import route_after_verification
from research_assistant.graph.state import create_initial_state
from research_assistant.schemas.evidence import VerificationResult


def test_create_initial_state_defaults() -> None:
    state = create_initial_state("Agentic AI security", max_loops=3)
    assert state["query"] == "Agentic AI security"
    assert state["loop_count"] == 0
    assert state["max_loops"] == 3
    assert state["error"] is None


def test_create_initial_state_rejects_invalid_max_loops() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        create_initial_state("Test", max_loops=0)


def test_route_goes_to_writer_when_sufficient() -> None:
    state = create_initial_state("Test", max_loops=2)
    state["loop_count"] = 1
    state["verification"] = VerificationResult(is_sufficient=True, confidence=0.9)
    assert route_after_verification(state) == "writer"


def test_route_retries_researcher_when_insufficient_under_limit() -> None:
    state = create_initial_state("Test", max_loops=2)
    state["loop_count"] = 1
    state["verification"] = VerificationResult(is_sufficient=False, confidence=0.4)
    assert route_after_verification(state) == "researcher"


def test_route_stops_at_max_loops() -> None:
    state = create_initial_state("Test", max_loops=2)
    state["loop_count"] = 2
    state["verification"] = VerificationResult(is_sufficient=False, confidence=0.4)
    assert route_after_verification(state) == "writer"


def test_route_exits_on_error() -> None:
    state = create_initial_state("Test", max_loops=2)
    state["error"] = "Planner failed"
    assert route_after_verification(state) == "writer"
