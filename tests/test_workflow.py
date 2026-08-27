"""
Smoke tests for the LangGraph workflow wiring itself (routing, fan-out/fan-in),
independent of any individual agent's logic. All agent node functions are
mocked, so no live API keys or network calls are needed.
"""

from unittest.mock import patch

import pytest

from graph.workflow import NeedsClarificationError, build_graph, run_analysis
from schemas.models import FinalReport, ParsedIdea


def _mock_parsed_idea(needs_clarification: bool, region="Austin, Texas") -> ParsedIdea:
    return ParsedIdea(
        category="Food & Beverage",
        subniche="Cold-pressed juice",
        product_or_service="Cold-pressed juice subscription",
        target_region=None if needs_clarification else region,
        business_model="D2C subscription",
        confidence="high",
        needs_clarification=needs_clarification,
        clarification_message=(
            "Please specify a target region/city/country for this idea."
            if needs_clarification
            else None
        ),
    )


def _mock_final_report() -> FinalReport:
    return FinalReport(
        category="Food & Beverage",
        target_region="Austin, Texas",
        market_summary="Solid market.",
        technical_summary="Feasible to build.",
        social_perceived_price_range="USD 10.00 - 15.00",
        actual_market_price_range="USD 12.00 - 18.00",
        recommended_price_band_low=11.0,
        recommended_price_band_high=16.0,
        feasibility_verdict="Highly Feasible",
        confidence_level="high",
        all_sources=["https://example.com"],
    )


def test_graph_halts_and_raises_when_clarification_needed():
    """When idea_parser flags needs_clarification, none of the research
    agents or synthesis should ever run, and run_analysis should raise."""
    with patch("graph.workflow.idea_parser", return_value={
        "parsed_idea": _mock_parsed_idea(needs_clarification=True),
        "needs_clarification": True,
        "clarification_message": "Please specify a target region/city/country for this idea.",
    }), \
         patch("graph.workflow.market_viability") as mocked_market, \
         patch("graph.workflow.social_sentiment") as mocked_social, \
         patch("graph.workflow.regional_pricing") as mocked_pricing, \
         patch("graph.workflow.technical_feasibility") as mocked_tech, \
         patch("graph.workflow.synthesis") as mocked_synthesis, \
         patch("graph.workflow._compiled_graph", None):

        with pytest.raises(NeedsClarificationError) as exc_info:
            run_analysis("A subscription cold-pressed juice service.")

    assert "target region" in exc_info.value.message
    mocked_market.assert_not_called()
    mocked_social.assert_not_called()
    mocked_pricing.assert_not_called()
    mocked_tech.assert_not_called()
    mocked_synthesis.assert_not_called()


def test_graph_fans_out_to_research_agents_then_synthesizes():
    """When a region is present, all four required research agents should
    run (in the fan-out) before synthesis runs (the fan-in), and
    run_analysis should return the FinalReport synthesis produced."""
    mock_report = _mock_final_report()

    with patch("graph.workflow.idea_parser", return_value={
        "parsed_idea": _mock_parsed_idea(needs_clarification=False),
        "needs_clarification": False,
        "clarification_message": None,
    }), \
         patch("graph.workflow.market_viability", return_value={"market_viability": None}) as mocked_market, \
         patch("graph.workflow.social_sentiment", return_value={"social_sentiment": None}) as mocked_social, \
         patch("graph.workflow.regional_pricing", return_value={"regional_pricing": None}) as mocked_pricing, \
         patch("graph.workflow.technical_feasibility", return_value={"technical_feasibility": None}) as mocked_tech, \
         patch("graph.workflow.synthesis", return_value={"final_report": mock_report}) as mocked_synthesis, \
         patch("graph.workflow._compiled_graph", None):

        result = run_analysis("A subscription cold-pressed juice service in Austin, Texas.")

    mocked_market.assert_called_once()
    mocked_social.assert_called_once()
    mocked_pricing.assert_called_once()
    mocked_tech.assert_called_once()
    mocked_synthesis.assert_called_once()
    assert result == mock_report


def test_instagram_node_excluded_from_graph_when_disabled():
    """With ENABLE_INSTAGRAM_AGENT left at its default (false), the compiled
    graph should not contain an instagram_sentiment node at all."""
    with patch("config.ENABLE_INSTAGRAM_AGENT", False):
        graph = build_graph()

    assert "instagram_sentiment" not in graph.get_graph().nodes


def test_instagram_node_included_in_graph_when_enabled():
    with patch("config.ENABLE_INSTAGRAM_AGENT", True):
        graph = build_graph()

    assert "instagram_sentiment" in graph.get_graph().nodes
