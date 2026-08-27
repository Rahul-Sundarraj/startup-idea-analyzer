"""
Shared LangGraph state for the Startup Idea Analyzer.

Every agent node receives the current `AnalyzerState` and returns a
partial dict of updates, which LangGraph shallow-merges into the state.
This is why the state is a `TypedDict` (LangGraph's native update-merging
model) rather than a Pydantic model, even though every *value* stored in
it is a validated Pydantic model from `schemas.models`.
"""

from typing import Optional, TypedDict

from schemas.models import (
    FinalReport,
    InstagramSentimentResult,
    MarketViabilityResult,
    ParsedIdea,
    RegionalPricingResult,
    SocialSentimentResult,
    TechnicalFeasibilityResult,
)


class AnalyzerState(TypedDict, total=False):
    # Original freeform input from the user.
    idea_text: str

    # Idea Parser output.
    parsed_idea: Optional[ParsedIdea]

    # Convenience top-level mirrors of ParsedIdea's clarification fields,
    # checked by the workflow right after the idea_parser node to decide
    # whether to halt before fanning out to the research agents.
    needs_clarification: bool
    clarification_message: Optional[str]

    # Parallel research agent outputs (fan-out / fan-in).
    market_viability: Optional[MarketViabilityResult]
    social_sentiment: Optional[SocialSentimentResult]
    regional_pricing: Optional[RegionalPricingResult]
    technical_feasibility: Optional[TechnicalFeasibilityResult]
    instagram_sentiment: Optional[InstagramSentimentResult]

    # Synthesis agent output.
    final_report: Optional[FinalReport]
