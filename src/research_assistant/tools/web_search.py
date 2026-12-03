"""Web search tool integrating Tavily API into SourceEvidence objects."""

import os
from typing import Any

from dotenv import load_dotenv
from tavily import TavilyClient

from research_assistant.agents.researcher import SearchFn, deduplicate_evidence
from research_assistant.schemas.evidence import SourceEvidence


def get_tavily_client() -> TavilyClient:
    """Create a TavilyClient using TAVILY_API_KEY from the environment."""
    load_dotenv()
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is not set in the environment or .env file.")
    return TavilyClient(api_key=api_key)


def _clamp_score(raw_score: Any) -> float:
    try:
        value = float(raw_score)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, value))


def tavily_search(
    query: str,
    max_results: int = 5,
    client: Any | None = None,
) -> list[SourceEvidence]:
    """Run a Tavily web search and return deduplicated SourceEvidence items."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query must not be empty.")

    tavily = client if client is not None else get_tavily_client()

    try:
        response = tavily.search(
            query=cleaned_query,
            max_results=max_results,
            search_depth="basic",
        )
    except Exception as exc:
        raise RuntimeError(f"Tavily search failed for '{cleaned_query}': {exc}") from exc

    raw_results = response.get("results", []) if isinstance(response, dict) else []
    evidence: list[SourceEvidence] = []

    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url", "")).strip()
        snippet = str(item.get("content", "")).strip()
        if not url or not snippet:
            continue
        title = str(item.get("title", "")).strip()
        score = _clamp_score(item.get("score", 0.5))
        pub_raw = item.get("published_date")
        pub_date = str(pub_raw).strip() if pub_raw else None
        evidence.append(
            SourceEvidence(
                url=url,
                title=title,
                snippet=snippet,
                published_date=pub_date,
                credibility_score=score,
            )
        )

    return deduplicate_evidence(evidence)


def make_tavily_search_fn(max_results: int = 5, client: Any | None = None) -> SearchFn:
    """Return a SearchFn callable compatible with Research Agent and LangGraph."""

    def _search(query: str) -> list[SourceEvidence]:
        return tavily_search(query=query, max_results=max_results, client=client)

    return _search
