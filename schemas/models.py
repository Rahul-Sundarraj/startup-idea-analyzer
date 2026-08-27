"""
Pydantic v2 models for every agent's output and the final synthesized report.

Every agent in this project MUST return one of these typed models rather
than free-form text. Agents validate their LLM output against the relevant
model before returning it to the LangGraph state, retrying once on
validation failure and falling back to a low-confidence default if the
retry also fails (see clients/groq_client.py).
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

# A simple, consistent confidence scale used across every agent output.
ConfidenceLevel = Literal["low", "medium", "high"]


class ParsedIdea(BaseModel):
    """Structured breakdown of the user's freeform startup idea text."""

    category: str = Field(description="Broad category, e.g. 'Food & Beverage', 'SaaS', 'Fashion'.")
    subniche: str = Field(description="More specific niche within the category.")
    product_or_service: str = Field(description="Short description of what is being sold.")
    target_region: Optional[str] = Field(
        default=None,
        description="City/country/region the idea targets. None if not specified by the user.",
    )
    business_model: str = Field(description="e.g. 'D2C subscription', 'one-time purchase', 'marketplace'.")
    confidence: ConfidenceLevel = "medium"
    needs_clarification: bool = Field(
        default=False,
        description="True if required info (e.g. target region) is missing and the graph should halt.",
    )
    clarification_message: Optional[str] = Field(
        default=None,
        description="Message to show the user explaining what additional info is needed.",
    )


class MarketViabilityResult(BaseModel):
    """Output of the Market Viability research agent."""

    market_size_summary: str = Field(description="Narrative summary of market size/TAM for this idea.")
    growth_trend: str = Field(description="Narrative summary of growth trend (growing/flat/declining, why).")
    key_competitors: list[str] = Field(default_factory=list)
    demand_signal_summary: str = Field(description="Summary of evidence of consumer/business demand.")
    sources: list[str] = Field(default_factory=list, description="URLs or citations backing this result.")
    confidence: ConfidenceLevel = "medium"


class SocialSentimentResult(BaseModel):
    """Output of the Social Sentiment agent (Reddit + Quora via Tavily)."""

    price_expectations: list[float] = Field(
        default_factory=list,
        description="Numeric price points mentioned or implied by social discussion, in the idea's local currency.",
    )
    common_complaints: list[str] = Field(default_factory=list)
    demand_signal_summary: str = Field(description="Summary of how people talk about wanting/needing this.")
    sources: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = "medium"
    note: Optional[str] = Field(
        default=None,
        description="Caveat about this result, e.g. that Reddit was disabled/unavailable and only Quora data was used.",
    )


class RegionalPricingResult(BaseModel):
    """Output of the Regional Pricing agent (SerpAPI Google Shopping)."""

    collected_prices: list[float] = Field(default_factory=list)
    currency: str = Field(default="USD")
    median_price: Optional[float] = None
    price_range_low: Optional[float] = None
    price_range_high: Optional[float] = None
    sources: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = "medium"


class TechnicalFeasibilityResult(BaseModel):
    """Output of the Technical Feasibility agent."""

    sourcing_notes: str = Field(description="Notes on sourcing materials/suppliers/tech stack needed.")
    build_complexity_summary: str = Field(description="Summary of how hard this is to actually build/launch.")
    regulatory_notes: str = Field(description="Relevant regulatory/compliance considerations, if any.")
    feasibility_score: int = Field(ge=1, le=10, description="1 (very hard) to 10 (very easy) to build/launch.")
    confidence: ConfidenceLevel = "medium"


class InstagramSentimentResult(BaseModel):
    """Output of the optional Instagram Sentiment agent (feature-flagged, Apify-backed)."""

    price_expectations: list[float] = Field(default_factory=list)
    common_complaints: list[str] = Field(default_factory=list)
    demand_signal_summary: str = Field(description="Summary of sentiment/demand signal from Instagram content.")
    sources: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = "medium"


class FinalReport(BaseModel):
    """The final, synthesized feasibility report shown to the user."""

    category: str
    target_region: str
    market_summary: str
    technical_summary: str
    social_perceived_price_range: str = Field(
        description="Human-readable price range implied by social sentiment, e.g. '$15 - $25'."
    )
    actual_market_price_range: str = Field(
        description="Human-readable price range from actual market/shopping data, e.g. '$18 - $30'."
    )
    recommended_price_band_low: float
    recommended_price_band_high: float
    feasibility_verdict: Literal["Highly Feasible", "Feasible with Caveats", "Not Recommended"]
    confidence_level: ConfidenceLevel
    all_sources: list[str] = Field(default_factory=list)
