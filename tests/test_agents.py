"""
Smoke tests for individual agents.

These tests mock out `clients.groq_client.call_llm` (and other external
clients as agents are added) so they can run without any live API keys.
Run with:

    pytest tests/test_agents.py
"""

from unittest.mock import patch

from agents.idea_parser import idea_parser
from schemas.models import ParsedIdea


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
