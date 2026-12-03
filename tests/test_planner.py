from typing import Any

import pytest

from research_assistant.agents.planner import create_research_plan
from research_assistant.schemas.research import ResearchPlan, ResearchTask


class FakeStructuredLLM:
    """Offline mock replacing llm.with_structured_output(ResearchPlan)."""

    def __init__(self, result: ResearchPlan | None = None, should_fail: bool = False) -> None:
        self._result = result
        self._should_fail = should_fail
        self.last_messages: list[Any] = []

    def invoke(self, messages: list[Any]) -> ResearchPlan:
        self.last_messages = messages
        if self._should_fail:
            raise ConnectionError("Simulated API outage")
        assert self._result is not None
        return self._result


class FakeLLM:
    def __init__(self, structured: FakeStructuredLLM) -> None:
        self._structured = structured
        self.schema: Any = None

    def with_structured_output(self, schema: Any) -> FakeStructuredLLM:
        self.schema = schema
        return self._structured


def test_create_research_plan_success() -> None:
    expected = ResearchPlan(
        original_query="Agentic AI security",
        subtasks=[
            ResearchTask(
                task_id="T1",
                question="What are the top vulnerabilities in AI agents?",
                search_queries=["agentic AI security vulnerabilities OWASP"],
            ),
            ResearchTask(
                task_id="T2",
                question="What defenses mitigate prompt injection in tool-using agents?",
                search_queries=["prompt injection defenses tool calling agents"],
            ),
        ],
        rationale="Cover both threats and mitigations.",
    )
    fake_structured = FakeStructuredLLM(result=expected)
    fake_llm = FakeLLM(fake_structured)

    plan = create_research_plan("  Agentic AI security  ", llm=fake_llm)

    assert fake_llm.schema is ResearchPlan
    assert len(plan.subtasks) == 2
    assert plan.subtasks[0].task_id == "T1"


def test_create_research_plan_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        create_research_plan("   ", llm=FakeLLM(FakeStructuredLLM()))


def test_create_research_plan_wraps_api_error() -> None:
    fake_llm = FakeLLM(FakeStructuredLLM(should_fail=True))
    with pytest.raises(RuntimeError, match="Planner agent failed"):
        create_research_plan("Agentic AI security", llm=fake_llm)
