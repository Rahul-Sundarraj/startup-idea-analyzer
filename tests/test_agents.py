"""
Smoke tests for individual agents.

These tests mock out `clients.groq_client.call_llm` (and other external
clients as agents are added) so they can run without any live API keys.
Run with:

    pytest tests/test_agents.py
"""

from unittest.mock import patch

from agents.idea_parser import idea_parser
from agents.market_viability import market_viability
from agents.regional_pricing import regional_pricing
from agents.instagram_sentiment import instagram_sentiment
from agents.social_sentiment import social_sentiment
from agents.synthesis import synthesis
from agents.technical_feasibility import technical_feasibility
from schemas.models import (
    FinalReport,
    InstagramSentimentResult,
    MarketViabilityResult,
    ParsedIdea,
    RegionalPricingResult,
    SocialSentimentResult,
    TechnicalFeasibilityResult,
)


def test_idea_parser_with_region_does_not_need_clarification():
    """When the LLM extracts a target_region, the graph should NOT halt."""
    mock_result = ParsedIdea(
        category="Food & Beverage",
        subniche="Cold-pressed juice",
        product_or_service="Subscription cold-pressed juice delivery",
        target_region="Austin, Texas",
        business_model="D2C subscription",
        confidence="high",
        needs_clarification=False,
        clarification_message=None,
    )

    with patch("agents.idea_parser.call_llm", return_value=mock_result) as mocked_call:
        state = {"idea_text": "A subscription cold-pressed juice service in Austin, Texas."}
        update = idea_parser(state)

    mocked_call.assert_called_once()
    assert update["parsed_idea"] == mock_result
    assert update["needs_clarification"] is False
    assert update["clarification_message"] is None


def test_idea_parser_without_region_needs_clarification():
    """When no region is specified, the agent must set needs_clarification=True."""
    mock_result = ParsedIdea(
        category="Food & Beverage",
        subniche="Cold-pressed juice",
        product_or_service="Subscription cold-pressed juice delivery",
        target_region=None,
        business_model="D2C subscription",
        confidence="medium",
        needs_clarification=True,
        clarification_message="Please specify a target region/city/country for this idea.",
    )

    with patch("agents.idea_parser.call_llm", return_value=mock_result):
        state = {"idea_text": "A subscription cold-pressed juice service."}
        update = idea_parser(state)

    assert update["needs_clarification"] is True
    assert update["clarification_message"]
    assert update["parsed_idea"].target_region is None


def test_idea_parser_falls_back_gracefully_on_llm_error():
    """If the Groq call fails outright, the agent should not raise - it
    should return a low-confidence result that halts for clarification."""
    from clients.groq_client import LLMCallError

    with patch("agents.idea_parser.call_llm", side_effect=LLMCallError("boom")):
        state = {"idea_text": "Some idea with no region."}
        update = idea_parser(state)

    assert update["parsed_idea"].confidence == "low"
    assert update["needs_clarification"] is True
    assert "technical issue" in update["clarification_message"]


def _sample_parsed_idea(**overrides) -> ParsedIdea:
    defaults = dict(
        category="Food & Beverage",
        subniche="Cold-pressed juice",
        product_or_service="Cold-pressed juice subscription",
        target_region="Austin, Texas",
        business_model="D2C subscription",
        confidence="high",
        needs_clarification=False,
        clarification_message=None,
    )
    defaults.update(overrides)
    return ParsedIdea(**defaults)


def test_regional_pricing_computes_median_and_iqr():
    """With multiple prices returned, median/IQR should be computed correctly."""
    mock_prices = [10.0, 12.0, 15.0, 20.0]
    mock_sources = ["https://example.com/a", "https://example.com/b"]

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch(
        "agents.regional_pricing.get_prices_and_sources",
        return_value=(mock_prices, mock_sources, "USD"),
    ):
        update = regional_pricing(state)

    result = update["regional_pricing"]
    assert result.collected_prices == mock_prices
    assert result.currency == "USD"
    assert result.median_price == 13.5
    assert result.sources == mock_sources
    assert result.confidence == "high"


def test_regional_pricing_handles_no_prices_found():
    """No results from SerpAPI should yield a low-confidence, empty result - not a crash."""
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.regional_pricing.get_prices_and_sources", return_value=([], [], "USD")):
        update = regional_pricing(state)

    result = update["regional_pricing"]
    assert result.collected_prices == []
    assert result.median_price is None
    assert result.confidence == "low"


def test_regional_pricing_handles_missing_parsed_idea():
    """If somehow called before idea_parser, should not crash - just low confidence."""
    update = regional_pricing({})
    assert update["regional_pricing"].confidence == "low"


def test_market_viability_summarizes_search_results_and_fills_real_sources():
    """Sources on the returned result should come from actual search results,
    not whatever the LLM echoed back - this guards against hallucinated citations."""
    mock_search_results = [
        {"title": "Juice market report", "url": "https://example.com/report", "content": "Growing 8% YoY."},
        {"title": "Competitor list", "url": "https://example.com/competitors", "content": "Top 3 brands..."},
    ]
    mock_llm_result = MarketViabilityResult(
        market_size_summary="Sizable and growing market.",
        growth_trend="Growing ~8% YoY.",
        key_competitors=["BrandA", "BrandB"],
        demand_signal_summary="Strong demand signal from search coverage.",
        sources=["https://hallucinated.example.com"],  # should get overwritten
        confidence="high",
    )

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.market_viability.search", return_value=mock_search_results), \
         patch("agents.market_viability.call_llm", return_value=mock_llm_result):
        update = market_viability(state)

    result = update["market_viability"]
    assert result.market_size_summary == "Sizable and growing market."
    assert set(result.sources) == {"https://example.com/report", "https://example.com/competitors"}


def test_market_viability_handles_no_search_results():
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.market_viability.search", return_value=[]):
        update = market_viability(state)

    result = update["market_viability"]
    assert result.confidence == "low"
    assert result.sources == []


def test_market_viability_handles_llm_error():
    from clients.groq_client import LLMCallError

    mock_search_results = [
        {"title": "Juice market report", "url": "https://example.com/report", "content": "Growing 8% YoY."},
    ]
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.market_viability.search", return_value=mock_search_results), \
         patch("agents.market_viability.call_llm", side_effect=LLMCallError("boom")):
        update = market_viability(state)

    result = update["market_viability"]
    assert result.confidence == "low"
    assert result.sources == ["https://example.com/report"]


def test_social_sentiment_combines_reddit_and_quora_sources_when_reddit_enabled():
    mock_reddit_posts = [
        {
            "title": "Anyone tried cold-pressed juice subscriptions?",
            "selftext": "I'd pay around $12 a bottle if it's fresh.",
            "score": 42,
            "permalink": "https://reddit.com/r/juice/1",
            "subreddit": "juice",
        }
    ]
    mock_quora_results = [
        {"title": "Is cold-pressed juice worth it?", "url": "https://quora.com/q1", "content": "Prices seem high."}
    ]
    mock_llm_result = SocialSentimentResult(
        price_expectations=[12.0],
        common_complaints=["Perceived as expensive"],
        demand_signal_summary="Moderate interest, price-sensitive.",
        sources=["https://hallucinated.example.com"],
        confidence="medium",
    )

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.social_sentiment.config.ENABLE_REDDIT_AGENT", True), \
         patch("agents.social_sentiment.search_posts", return_value=mock_reddit_posts), \
         patch("agents.social_sentiment.search_quora", return_value=mock_quora_results), \
         patch("agents.social_sentiment.call_llm", return_value=mock_llm_result):
        update = social_sentiment(state)

    result = update["social_sentiment"]
    assert result.price_expectations == [12.0]
    assert set(result.sources) == {"https://reddit.com/r/juice/1", "https://quora.com/q1"}
    # Both sources contributed - confidence is left exactly as the LLM returned it, and no caveat note.
    assert result.confidence == "medium"
    assert result.note is None


def test_social_sentiment_handles_no_discussion_found():
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.social_sentiment.config.ENABLE_REDDIT_AGENT", False), \
         patch("agents.social_sentiment.search_posts", return_value=[]), \
         patch("agents.social_sentiment.search_quora", return_value=[]):
        update = social_sentiment(state)

    result = update["social_sentiment"]
    assert result.confidence == "low"
    assert result.price_expectations == []


def test_social_sentiment_skips_reddit_and_uses_quora_only_when_disabled():
    """With ENABLE_REDDIT_AGENT off (the default), search_posts must never be
    called, and the result should note the single-source caveat with
    confidence stepped down one level from what the LLM returned."""
    mock_quora_results = [
        {"title": "Is cold-pressed juice worth it?", "url": "https://quora.com/q1", "content": "Prices seem high."}
    ]
    mock_llm_result = SocialSentimentResult(
        price_expectations=[12.0],
        common_complaints=["Perceived as expensive"],
        demand_signal_summary="Moderate interest, price-sensitive.",
        confidence="medium",
    )

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.social_sentiment.config.ENABLE_REDDIT_AGENT", False), \
         patch("agents.social_sentiment.search_posts") as mocked_reddit, \
         patch("agents.social_sentiment.search_quora", return_value=mock_quora_results), \
         patch("agents.social_sentiment.call_llm", return_value=mock_llm_result):
        update = social_sentiment(state)

    mocked_reddit.assert_not_called()
    result = update["social_sentiment"]
    assert result.sources == ["https://quora.com/q1"]
    assert result.confidence == "low"  # stepped down from "medium"
    assert result.note is not None and "disabled" in result.note


def test_social_sentiment_steps_down_confidence_when_reddit_enabled_but_empty():
    """Even with the flag on, if Reddit simply returns nothing, the result
    is still single-source and should get the same confidence step-down."""
    mock_quora_results = [
        {"title": "Is cold-pressed juice worth it?", "url": "https://quora.com/q1", "content": "Prices seem high."}
    ]
    mock_llm_result = SocialSentimentResult(
        demand_signal_summary="Moderate interest.",
        confidence="high",
    )

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.social_sentiment.config.ENABLE_REDDIT_AGENT", True), \
         patch("agents.social_sentiment.search_posts", return_value=[]), \
         patch("agents.social_sentiment.search_quora", return_value=mock_quora_results), \
         patch("agents.social_sentiment.call_llm", return_value=mock_llm_result):
        update = social_sentiment(state)

    result = update["social_sentiment"]
    assert result.confidence == "medium"  # stepped down from "high"
    assert "No Reddit discussion" in result.note


def test_technical_feasibility_uses_search_context_when_available():
    mock_results = [
        {"title": "Cold press equipment suppliers", "url": "https://example.com/s", "content": "Widely available."}
    ]
    mock_llm_result = TechnicalFeasibilityResult(
        sourcing_notes="Equipment and produce suppliers are widely available.",
        build_complexity_summary="Moderate - requires cold-chain logistics.",
        regulatory_notes="Requires local food handling permits.",
        feasibility_score=7,
        confidence="high",
    )

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.technical_feasibility.search", return_value=mock_results), \
         patch("agents.technical_feasibility.call_llm", return_value=mock_llm_result) as mocked_call:
        update = technical_feasibility(state)

    mocked_call.assert_called_once()
    result = update["technical_feasibility"]
    assert result.feasibility_score == 7
    assert result.confidence == "high"


def test_technical_feasibility_still_calls_llm_with_no_search_results():
    """Feasibility is a reasoning task - it should still produce an assessment
    from general knowledge even with zero search hits, rather than defaulting."""
    mock_llm_result = TechnicalFeasibilityResult(
        sourcing_notes="Likely accessible based on general knowledge.",
        build_complexity_summary="Moderate.",
        regulatory_notes="Unclear without more data.",
        feasibility_score=6,
        confidence="medium",
    )
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.technical_feasibility.search", return_value=[]), \
         patch("agents.technical_feasibility.call_llm", return_value=mock_llm_result) as mocked_call:
        update = technical_feasibility(state)

    mocked_call.assert_called_once()
    assert update["technical_feasibility"].feasibility_score == 6


def test_technical_feasibility_handles_llm_error():
    from clients.groq_client import LLMCallError

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.technical_feasibility.search", return_value=[]), \
         patch("agents.technical_feasibility.call_llm", side_effect=LLMCallError("boom")):
        update = technical_feasibility(state)

    assert update["technical_feasibility"].confidence == "low"


def _mock_llm_final_report() -> FinalReport:
    # Deliberately wrong/placeholder numeric fields and sources - synthesis()
    # must overwrite these with its own deterministic computation.
    return FinalReport(
        category="WRONG",
        target_region="WRONG",
        market_summary="Solid demand and a growing market per the Market Viability data.",
        technical_summary="Moderate complexity but accessible sourcing per Technical Feasibility.",
        social_perceived_price_range="placeholder",
        actual_market_price_range="placeholder",
        recommended_price_band_low=0.0,
        recommended_price_band_high=0.0,
        feasibility_verdict="Feasible with Caveats",
        confidence_level="high",
        all_sources=["https://hallucinated.example.com"],
    )


def test_synthesis_computes_price_bands_and_overrides_llm_placeholders():
    state = {
        "parsed_idea": _sample_parsed_idea(),
        "market_viability": MarketViabilityResult(
            market_size_summary="Large and growing.",
            growth_trend="Growing 8% YoY.",
            key_competitors=["BrandA"],
            demand_signal_summary="Strong.",
            sources=["https://example.com/market"],
            confidence="high",
        ),
        "social_sentiment": SocialSentimentResult(
            price_expectations=[10.0, 12.0],
            common_complaints=["Pricey"],
            demand_signal_summary="Moderate.",
            sources=["https://reddit.com/1"],
            confidence="medium",
        ),
        "regional_pricing": RegionalPricingResult(
            collected_prices=[15.0, 18.0, 20.0],
            currency="USD",
            median_price=18.0,
            price_range_low=15.0,
            price_range_high=20.0,
            sources=["https://example.com/shop"],
            confidence="high",
        ),
        "technical_feasibility": TechnicalFeasibilityResult(
            sourcing_notes="Accessible.",
            build_complexity_summary="Moderate.",
            regulatory_notes="None identified.",
            feasibility_score=7,
            confidence="high",
        ),
    }

    with patch("agents.synthesis.call_llm", return_value=_mock_llm_final_report()) as mocked_call:
        update = synthesis(state)

    mocked_call.assert_called_once()
    report = update["final_report"]

    # Deterministic fields must reflect real input data, not the LLM's placeholders.
    assert report.category == "Food & Beverage"
    assert report.target_region == "Austin, Texas"
    assert set(report.all_sources) == {
        "https://example.com/market",
        "https://reddit.com/1",
        "https://example.com/shop",
    }
    assert "USD" in report.social_perceived_price_range
    assert "USD" in report.actual_market_price_range
    assert report.recommended_price_band_low > 0
    assert report.recommended_price_band_high >= report.recommended_price_band_low
    # Narrative fields come through from the LLM untouched.
    assert report.feasibility_verdict == "Feasible with Caveats"


def test_synthesis_forces_low_confidence_when_no_price_data_at_all():
    state = {
        "parsed_idea": _sample_parsed_idea(),
        "market_viability": None,
        "social_sentiment": SocialSentimentResult(demand_signal_summary="None.", confidence="low"),
        "regional_pricing": RegionalPricingResult(confidence="low"),
        "technical_feasibility": None,
    }
    mock_report = _mock_llm_final_report()
    mock_report.confidence_level = "high"  # LLM overconfident - agent should override this

    with patch("agents.synthesis.call_llm", return_value=mock_report):
        update = synthesis(state)

    report = update["final_report"]
    assert report.confidence_level == "low"
    assert report.social_perceived_price_range == "Not enough data"
    assert report.actual_market_price_range == "Not enough data"


def test_synthesis_falls_back_gracefully_on_llm_error():
    from clients.groq_client import LLMCallError

    state = {
        "parsed_idea": _sample_parsed_idea(),
        "market_viability": None,
        "social_sentiment": None,
        "regional_pricing": None,
        "technical_feasibility": None,
    }

    with patch("agents.synthesis.call_llm", side_effect=LLMCallError("boom")):
        update = synthesis(state)

    report = update["final_report"]
    assert report.feasibility_verdict == "Not Recommended"
    assert report.confidence_level == "low"
    assert report.category == "Food & Beverage"


def test_instagram_sentiment_disabled_by_default():
    """With ENABLE_INSTAGRAM_AGENT unset/false, the agent must short-circuit
    and never touch Apify or Groq at all."""
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.instagram_sentiment.config.ENABLE_INSTAGRAM_AGENT", False), \
         patch("agents.instagram_sentiment.get_instagram_posts") as mocked_apify:
        update = instagram_sentiment(state)

    mocked_apify.assert_not_called()
    assert update["instagram_sentiment"].confidence == "low"


def test_instagram_sentiment_enabled_summarizes_posts():
    mock_posts = [
        {"caption": "Loving this juice, worth every $10!", "likesCount": 120, "commentsCount": 5, "url": "https://instagram.com/p/1"}
    ]
    mock_llm_result = InstagramSentimentResult(
        price_expectations=[10.0],
        common_complaints=[],
        demand_signal_summary="High engagement.",
        sources=["https://hallucinated.example.com"],
        confidence="medium",
    )

    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.instagram_sentiment.config.ENABLE_INSTAGRAM_AGENT", True), \
         patch("agents.instagram_sentiment.get_instagram_posts", return_value=mock_posts), \
         patch("agents.instagram_sentiment.call_llm", return_value=mock_llm_result):
        update = instagram_sentiment(state)

    result = update["instagram_sentiment"]
    assert result.price_expectations == [10.0]
    assert result.sources == ["https://instagram.com/p/1"]


def test_instagram_sentiment_enabled_but_no_posts_found():
    state = {"parsed_idea": _sample_parsed_idea()}

    with patch("agents.instagram_sentiment.config.ENABLE_INSTAGRAM_AGENT", True), \
         patch("agents.instagram_sentiment.get_instagram_posts", return_value=[]):
        update = instagram_sentiment(state)

    assert update["instagram_sentiment"].confidence == "low"
