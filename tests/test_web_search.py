from typing import Any

import pytest

from research_assistant.tools.web_search import make_tavily_search_fn, tavily_search


class FakeTavilyClient:
    def __init__(self, response: dict[str, Any] | None = None, should_fail: bool = False) -> None:
        self._response = response or {}
        self._should_fail = should_fail

    def search(self, **kwargs: Any) -> dict[str, Any]:
        if self._should_fail:
            raise ConnectionError("Simulated network error")
        return self._response


def test_tavily_search_parses_and_deduplicates() -> None:
    fake_response = {
        "results": [
            {
                "url": "https://owasp.org/llm/",
                "title": "OWASP LLM Top 10",
                "content": "Prompt injection is #1.",
                "score": 0.92,
            },
            {
                "url": "https://owasp.org/llm",
                "title": "Duplicate",
                "content": "Duplicate snippet.",
                "score": 0.80,
            },
            {
                "url": "",
                "title": "Missing URL",
                "content": "Should be skipped.",
            },
            {
                "url": "https://example.com/high-score",
                "title": "Clamped Score",
                "content": "Score above 1 gets clamped.",
                "score": 1.8,
            },
        ]
    }
    client = FakeTavilyClient(response=fake_response)

    results = tavily_search("agentic AI security", client=client)

    assert len(results) == 2
    assert results[0].url == "https://owasp.org/llm/"
    assert results[0].credibility_score == 0.92
    assert results[1].credibility_score == 1.0


def test_tavily_search_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        tavily_search("   ", client=FakeTavilyClient())


def test_tavily_search_wraps_api_error() -> None:
    with pytest.raises(RuntimeError, match="Tavily search failed"):
        tavily_search("agentic AI", client=FakeTavilyClient(should_fail=True))


def test_make_tavily_search_fn_adapter() -> None:
    client = FakeTavilyClient(
        response={
            "results": [
                {
                    "url": "https://example.com/1",
                    "title": "Example",
                    "content": "Valid snippet.",
                    "score": 0.7,
                }
            ]
        }
    )
    search_fn = make_tavily_search_fn(max_results=3, client=client)
    items = search_fn("test query")
    assert len(items) == 1
    assert items[0].title == "Example"
