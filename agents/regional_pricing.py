"""
Regional Pricing agent.

Collects real-world price listings for the idea's product/service in its
target region via SerpAPI's Google Shopping engine, then computes summary
statistics (median, IQR-based low/high range) with Pandas.

Note: unlike the other research agents, this one does NOT route its data
through Groq. SerpAPI already returns structured numeric prices, so
handing them to an LLM to "summarize" would only add a chance of
hallucinated numbers with no benefit - the median/range are computed
deterministically instead. Groq is reserved for the agents that genuinely
need to extract structure out of unstructured text/results.
"""

import pandas as pd

from clients.serpapi_client import get_prices_and_sources
from graph.state import AnalyzerState
from schemas.models import RegionalPricingResult


def _confidence_from_sample_size(n: int) -> str:
    if n >= 4:
        return "high"
    if n >= 1:
        return "medium"
    return "low"


def regional_pricing(state: AnalyzerState) -> dict:
    """LangGraph node: fetch and summarize regional shopping prices."""
    parsed_idea = state.get("parsed_idea")

    if parsed_idea is None:
        return {
            "regional_pricing": RegionalPricingResult(
                confidence="low",
                sources=[],
            )
        }

    query = f"{parsed_idea.product_or_service} {parsed_idea.subniche}".strip()

    try:
        prices, sources, currency = get_prices_and_sources(
            query=query, location=parsed_idea.target_region
        )
    except Exception:  # noqa: BLE001 - never let a pricing lookup crash the graph
        prices, sources, currency = [], [], "USD"

    if not prices:
        result = RegionalPricingResult(
            collected_prices=[],
            currency=currency,
            median_price=None,
            price_range_low=None,
            price_range_high=None,
            sources=sources,
            confidence="low",
        )
        return {"regional_pricing": result}

    series = pd.Series(prices)
    median_price = float(series.median())
    price_range_low = float(series.quantile(0.25))
    price_range_high = float(series.quantile(0.75))

    result = RegionalPricingResult(
        collected_prices=prices,
        currency=currency,
        median_price=median_price,
        price_range_low=price_range_low,
        price_range_high=price_range_high,
        sources=sources,
        confidence=_confidence_from_sample_size(len(prices)),
    )
    return {"regional_pricing": result}
