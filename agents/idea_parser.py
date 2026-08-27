"""
Idea Parser agent.

Takes the user's freeform startup idea text and extracts a structured
`ParsedIdea` (category, subniche, business model, target region, etc.).

Important region-fallback rule: this agent must NEVER assume a default
target region. If the idea text doesn't specify one, it sets
`needs_clarification=True` with a message asking the user to provide one.
The workflow checks this flag right after this node and halts before
fanning out to the research agents if it's set.
"""

from clients.groq_client import LLMCallError, call_llm
from config import SMALL_MODEL
from graph.state import AnalyzerState
from schemas.models import ParsedIdea

_SYSTEM_PROMPT = """\
You are the Idea Parser for a startup feasibility analysis tool. Given a
freeform description of a startup idea, extract a structured breakdown of it.

Rules:
- `target_region` must be the specific city, country, or region the idea is
  targeting. If the user's text does NOT clearly specify a target region,
  leave `target_region` null - do NOT guess or default to any region
  (not even a large/common market).
- If `target_region` is null, set `needs_clarification` to true and set
  `clarification_message` to a short, friendly request for the user to
  specify a target region/city/country. Otherwise set `needs_clarification`
  to false and leave `clarification_message` null.
- `confidence` should reflect how clear/complete the idea description was.
"""


def idea_parser(state: AnalyzerState) -> dict:
    """LangGraph node: parse `state["idea_text"]` into a `ParsedIdea`."""
    idea_text = state["idea_text"]

    try:
        parsed = call_llm(
            prompt=f"Startup idea:\n{idea_text}",
            model=SMALL_MODEL,
            response_schema=ParsedIdea,
            system_prompt=_SYSTEM_PROMPT,
        )
    except LLMCallError as exc:
        # Can't parse the idea at all - halt the graph and surface the
        # problem to the user via the same clarification mechanism used
        # for missing-region input, rather than crashing.
        parsed = ParsedIdea(
            category="Unknown",
            subniche="Unknown",
            product_or_service=idea_text[:200],
            target_region=None,
            business_model="Unknown",
            confidence="low",
            needs_clarification=True,
            clarification_message=(
                "We couldn't analyze your idea due to a technical issue "
                f"({exc}). Please try submitting it again."
            ),
        )

    return {
        "parsed_idea": parsed,
        "needs_clarification": parsed.needs_clarification,
        "clarification_message": parsed.clarification_message,
    }
