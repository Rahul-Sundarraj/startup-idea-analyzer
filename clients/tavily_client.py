"""
Thin wrapper around the Tavily search API.

Used for general web search (market research) and for scoped sentiment
search on Quora via a `site:quora.com` query - Quora itself is never
scraped directly, only searched through Tavily.
"""

import time
from typing import Optional

from tavily import TavilyClient

import config

_client: Optional[TavilyClient] = None


class TavilySearchError(Exception):
    """Raised when a Tavily search fails outright after retries."""


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        if not config.TAVILY_API_KEY:
            raise TavilySearchError("TAVILY_API_KEY is not set. Add it to your .env file.")
        _client = TavilyClient(api_key=config.TAVILY_API_KEY)
    return _client


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    return "429" in str(exc) or "rate limit" in str(exc).lower()


def search(query: str, max_results: int = 5, search_depth: str = "basic") -> list[dict]:
    """
    Run a general Tavily web search.

    Returns a list of result dicts with at least "title", "url", "content"
    keys (as returned by the Tavily SDK). Returns an empty list (rather
    than raising) if the API call ultimately fails, so a single search
    failure doesn't have to crash an entire agent.
    """
    client = _get_client()

    for attempt in range(1, config.HTTP_RETRY_ATTEMPTS + 1):
        try:
            response = client.search(query=query, max_results=max_results, search_depth=search_depth)
            return response.get("results", [])
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit_error(exc) and attempt < config.HTTP_RETRY_ATTEMPTS:
                time.sleep(config.HTTP_RETRY_BACKOFF_SECONDS * attempt)
                continue
            # Search failures are non-fatal for the calling agent; log-ish and return empty.
            return []

    return []


def search_quora(query: str, max_results: int = 5) -> list[dict]:
    """
    Search Quora content for a query via Tavily's `site:quora.com` scoping
    (no direct scraping of Quora).
    """
    scoped_query = f"site:quora.com {query}"
    return search(scoped_query, max_results=max_results)
