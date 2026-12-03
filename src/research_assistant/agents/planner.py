"""Planner Agent: decomposes a user query into structured research subtasks."""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from research_assistant.schemas.research import ResearchPlan

PLANNER_SYSTEM_PROMPT = """You are a senior research planner.
Break the user's research question into 2 to 4 focused, non-overlapping subtasks.
For each subtask:
- Assign a short task_id (e.g., T1, T2, T3).
- Write a clear, specific sub-question.
- Provide 1 to 3 concise web search queries that will retrieve factual evidence.
Keep the plan grounded in the user's exact topic."""


def get_default_llm(model: str | None = None, temperature: float = 0.2) -> Any:
    """Create a Gemini chat model using GEMINI_API_KEY from the environment."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in the environment or .env file.")
    resolved_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=temperature,
        google_api_key=api_key,
    )


def create_research_plan(query: str, llm: Any | None = None) -> ResearchPlan:
    """Generate a structured ResearchPlan for the given user query."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Research query must not be empty.")

    model = llm if llm is not None else get_default_llm()
    structured_llm = model.with_structured_output(ResearchPlan)

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Research question: {cleaned_query}"),
    ]

    try:
        plan = structured_llm.invoke(messages)
    except Exception as exc:
        raise RuntimeError(f"Planner agent failed to generate a plan: {exc}") from exc

    if not isinstance(plan, ResearchPlan):
        return ResearchPlan.model_validate(plan)
    return plan
