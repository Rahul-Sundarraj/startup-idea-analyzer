"""
Thin wrapper around SerpAPI's Google Shopping engine, used to collect
real-world regional pricing data for a product/service.
"""

import re
import time
from typing import Optional

from serpapi import GoogleSearch

import config

_PRICE_PATTERN = re.compile(r"[\d,]+\.?\d*")


class SerpApiSearchError(Exception):
    """Raised when a SerpAPI search fails outright after retries."""


def _is_rate_limit_error(exc: Exception) -> bool:
    return "429" in str(exc) or "rate limit" in str(exc).lower()


def _parse_price(raw_price: str) -> Optional[float]:
    """Extract a numeric value from a price string like '$19.99' or '₹1,499'."""
    if not raw_price:
        return None
    match = _PRICE_PATTERN.search(raw_price.replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def _detect_currency(raw_price: str) -> str:
    """Very lightweight currency-symbol detection; defaults to USD."""
    symbol_map = {
        "$": "USD",
        "₹": "INR",
        "€": "EUR",
        "£": "GBP",
        "¥": "JPY",
    }
    for symbol, code in symbol_map.items():
        if symbol in raw_price:
            return code
    return "USD"


def search_shopping(query: str, location: Optional[str] = None, num_results: int = 10) -> list[dict]:
    """
    Run a Google Shopping search via SerpAPI.

    Returns the raw `shopping_results` list (each a dict with keys like
    "title", "price", "source", "link"). Returns an empty list rather than
    raising if the call ultimately fails.
    """
    if not config.SERPAPI_API_KEY:
        return []

    params = {
        "engine": "google_shopping",
        "q": query,
        "api_key": config.SERPAPI_API_KEY,
        "num": num_results,
    }
    if location:
        params["location"] = location

    for attempt in range(1, config.HTTP_RETRY_ATTEMPTS + 1):
        try:
            results = GoogleSearch(params).get_dict()
            if "error" in results:
                raise SerpApiSearchError(results["error"])
            return results.get("shopping_results", [])
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit_error(exc) and attempt < config.HTTP_RETRY_ATTEMPTS:
                time.sleep(config.HTTP_RETRY_BACKOFF_SECONDS * attempt)
                continue
            return []

    return []


def get_prices_and_sources(
    query: str, location: Optional[str] = None, num_results: int = 10
) -> tuple[list[float], list[str], str]:
    """
    Convenience helper: run a shopping search and return
    (numeric prices, source links, detected currency).
    """
    raw_results = search_shopping(query, location=location, num_results=num_results)

    prices: list[float] = []
    sources: list[str] = []
    currency = "USD"

    for item in raw_results:
        raw_price = item.get("price", "")
        parsed = _parse_price(raw_price)
        if parsed is not None:
            prices.append(parsed)
            currency = _detect_currency(raw_price)
        link = item.get("link") or item.get("product_link")
        if link:
            sources.append(link)

    return prices, sources, currency
