"""
Synthesis agent.

Pulls every upstream agent's structured result out of state, combines all
collected price data with Pandas (median + IQR), and asks the larger 70B
Groq model to produce the final, well-reasoned `FinalReport` - a
feasibility verdict, overall confidence, and narrative summaries.

To keep the numbers trustworthy, this agent computes the price ranges and
compiles the final source list itself (deterministically) and overwrites
whatever the LLM returned for those fields - the same pattern the
market_viability/social_sentiment agents use for `sources`. The LLM is
relied on only for the qualitative judgment calls: summaries and verdict.
"""

from typing import Optional

import pandas as pd

from clients.groq_client import LLMCallError, call_llm
from config import SYNTHESIS_MODEL
from graph.state import AnalyzerState
from schemas.models import FinalReport

_SYSTEM_PROMPT = """\
You are the Synthesis analyst for a startup feasibility tool. You are given
the structured outputs of four (or five) upstream research agents - market
viability, social sentiment, regional pricing, technical feasibility, and
optionally Instagram sentiment - for one startup idea. Combine them into a
single, well-reasoned final report.

Rules:
- `feasibility_verdict` must be exactly one of: "Highly Feasible",
  "Feasible with Caveats", "Not Recommended". Base it on market viability,
  the technical feasibility_score, and demand signals together - a great
  market paired with very low technical feasibility (or vice versa) should
  land on "Feasible with Caveats" at best.
- `confidence_level` should reflect the weakest-confidence upstream input
  you relied on most heavily - do not report high confidence if key inputs
  were low confidence.
- `market_summary` and `technical_summary` should each be a few sentences
  referencing concrete facts from the provided data (not generic filler),
  and should mention which upstream source(s) back the key claims.
- Numeric price fields and the source list will be recalculated
  deterministically after your response, so reasonable placeholders there
  are fine - focus your effort on the narrative fields and the verdict.
"""


def _price_stats(prices: list[float]) -> Optional[tuple[float, float, float]]:
    """Return (low, median, high) via IQR for a numeric price list, or None if empty."""
    if not prices:
        return None
    series = pd.Series(prices)
    if len(prices) == 1:
        value = float(series.iloc[0])
        return value, value, value
    return (
        float(series.quantile(0.25)),
        float(series.median()),
        float(series.quantile(0.75)),
    )


def _format_range(stats: Optional[tuple[float, float, float]], currency: str) -> str:
    if stats is None:
        return "Not enough data"
    low, _median, high = stats
    return f"{currency} {low:,.2f} - {high:,.2f}"


def synthesis(state: AnalyzerState) -> dict:
    """LangGraph node: combine all upstream results into the FinalReport."""
    parsed_idea = state.get("parsed_idea")
    market = state.get("market_viability")
    social = state.get("social_sentiment")
    regional = state.get("regional_pricing")
    technical = state.get("technical_feasibility")
    instagram = state.get("instagram_sentiment")

    currency = regional.currency if regional else "USD"

    # Social-side price signal: what people say they'd pay/expect (social + Instagram).
    social_prices = list(social.price_expectations) if social else []
    if instagram:
        social_prices += list(instagram.price_expectations)
    social_stats = _price_stats(social_prices)

    # Actual market-side price signal: real listings from regional pricing.
    actual_prices = list(regional.collected_prices) if regional else []
    actual_stats = _price_stats(actual_prices)

    # Combined recommendation: every price data point we have, from both sides.
    combined_stats = _price_stats(social_prices + actual_prices)
    if combined_stats:
        recommended_low, _combined_median, recommended_high = combined_stats
    else:
        recommended_low, recommended_high = 0.0, 0.0

    all_sources = list(
        dict.fromkeys(
            (market.sources if market else [])
            + (social.sources if social else [])
            + (regional.sources if regional else [])
            + (instagram.sources if instagram else [])
        )
    )

    has_any_price_data = bool(social_prices or actual_prices)
    resolved_region = parsed_idea.target_region if (parsed_idea and parsed_idea.target_region) else "Unknown"
    resolved_category = parsed_idea.category if parsed_idea else "Unknown"

    prompt = (
        f"Idea: {parsed_idea.product_or_service if parsed_idea else 'Unknown'} "
        f"({resolved_category} / {parsed_idea.subniche if parsed_idea else 'Unknown'}), "
        f"business model: {parsed_idea.business_model if parsed_idea else 'Unknown'}, "
        f"target region: {resolved_region}.\n\n"
        # `sources` is excluded from every payload below - it's often the
        # largest part of each result (dozens of URLs) and the LLM has
        # already been told not to bother with sources/numbers; the real
        # source list is compiled deterministically into `all_sources`
        # above instead. Keeping it out of the prompt matters in practice:
        # Groq's free tier caps some models at a fairly low tokens-per-minute
        # budget, and a full sources dump can blow past it on its own.
        f"Market Viability: {market.model_dump_json(exclude={'sources'}) if market else 'No data.'}\n\n"
        f"Social Sentiment: {social.model_dump_json(exclude={'sources'}) if social else 'No data.'}\n\n"
        f"Regional Pricing: {regional.model_dump_json(exclude={'sources'}) if regional else 'No data.'}\n\n"
        f"Technical Feasibility: {technical.model_dump_json() if technical else 'No data.'}\n\n"
        + (f"Instagram Sentiment: {instagram.model_dump_json(exclude={'sources'})}\n\n" if instagram else "")
        + f"Computed social-perceived price range: {_format_range(social_stats, currency)}\n"
        f"Computed actual-market price range: {_format_range(actual_stats, currency)}\n"
        f"Computed recommended price band: {currency} {recommended_low:,.2f} - {recommended_high:,.2f}"
    )

    try:
        report = call_llm(
            prompt=prompt,
            model=SYNTHESIS_MODEL,
            response_schema=FinalReport,
            system_prompt=_SYSTEM_PROMPT,
        )
    except LLMCallError:
        report = FinalReport(
            category=resolved_category,
            target_region=resolved_region,
            market_summary="Could not be synthesized due to a technical issue.",
            technical_summary="Could not be synthesized due to a technical issue.",
            social_perceived_price_range=_format_range(social_stats, currency),
            actual_market_price_range=_format_range(actual_stats, currency),
            recommended_price_band_low=recommended_low,
            recommended_price_band_high=recommended_high,
            feasibility_verdict="Not Recommended",
            confidence_level="low",
            all_sources=all_sources,
        )

    # Recalculate the deterministic fields regardless of what the LLM
    # returned, so numbers/sources always match the underlying data exactly.
    report.category = resolved_category
    report.target_region = resolved_region
    report.social_perceived_price_range = _format_range(social_stats, currency)
    report.actual_market_price_range = _format_range(actual_stats, currency)
    report.recommended_price_band_low = recommended_low
    report.recommended_price_band_high = recommended_high
    report.all_sources = all_sources
    if not has_any_price_data:
        report.confidence_level = "low"

    return {"final_report": report}
