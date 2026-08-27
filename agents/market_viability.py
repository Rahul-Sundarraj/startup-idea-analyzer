"""
Market Viability agent.

Uses Tavily web search to gather market-size, growth-trend, and competitor
signal for the idea, then asks Groq to distill that into a structured
`MarketViabilityResult`.
"""

from clients.groq_client import LLMCallError, call_llm
from clients.tavily_client import search
from config import SMALL_MODEL
from graph.state import AnalyzerState
from schemas.models import MarketViabilityResult

_SYSTEM_PROMPT = """\
You are the Market Viability analyst for a startup feasibility tool. You are
given raw web search snippets about a startup idea's market. Distill them
into a concise, evidence-based assessment: market size, growth trend, key
competitors, and demand signal. Do not invent facts not supported by the
snippets - if the snippets are thin or inconclusive, say so plainly and use
a lower confidence level. Leave `sources` as an empty list; it will be
filled in separately from the actual search results.
"""


def _build_context(results: list[dict]) -> str:
    lines = []
    for item in results:
        title = item.get("title", "")
        url = item.get("url", "")
        content = item.get("content", "")
        lines.append(f"- {title} ({url}): {content}")
    return "\n".join(lines)


def market_viability(state: AnalyzerState) -> dict:
    """LangGraph node: research and summarize market viability."""
    parsed_idea = state.get("parsed_idea")

    if parsed_idea is None:
        return {"market_viability": MarketViabilityResult(
            market_size_summary="No data available.",
            growth_trend="Unknown",
            demand_signal_summary="No data available.",
            confidence="low",
        )}

    region = parsed_idea.target_region or ""
    market_results = search(
        f"{parsed_idea.category} {parsed_idea.subniche} market size growth trend {region}"
    )
    competitor_results = search(
        f"{parsed_idea.product_or_service} competitors {region}"
    )
    all_results = market_results + competitor_results

    collected_sources = list(
        dict.fromkeys(item.get("url") for item in all_results if item.get("url"))
    )

    if not all_results:
        result = MarketViabilityResult(
            market_size_summary="No market data could be found for this idea/region.",
            growth_trend="Unknown - insufficient search data.",
            key_competitors=[],
            demand_signal_summary="No demand data could be found for this idea/region.",
            sources=[],
            confidence="low",
        )
        return {"market_viability": result}

    context = _build_context(all_results)
    prompt = (
        f"Startup idea: {parsed_idea.product_or_service} "
        f"({parsed_idea.category} / {parsed_idea.subniche}) targeting {region or 'an unspecified region'}.\n\n"
        f"Web search snippets:\n{context}"
    )

    try:
        result = call_llm(
            prompt=prompt,
            model=SMALL_MODEL,
            response_schema=MarketViabilityResult,
            system_prompt=_SYSTEM_PROMPT,
        )
        result.sources = collected_sources
    except LLMCallError:
        result = MarketViabilityResult(
            market_size_summary="Market data was found but could not be summarized due to a technical issue.",
            growth_trend="Unknown",
            key_competitors=[],
            demand_signal_summary="Unavailable due to a technical issue.",
            sources=collected_sources,
            confidence="low",
        )

    return {"market_viability": result}
