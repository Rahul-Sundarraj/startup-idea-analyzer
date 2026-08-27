"""
Technical Feasibility agent.

Unlike the other research agents, feasibility is mostly a reasoning task
rather than a pure data-lookup task, so this agent always calls Groq -
enriched with a couple of targeted Tavily searches (sourcing/regulatory)
when available, but still useful from the model's general knowledge if
those searches come back empty.
"""

from clients.groq_client import LLMCallError, call_llm
from clients.tavily_client import search
from config import SMALL_MODEL
from graph.state import AnalyzerState
from schemas.models import TechnicalFeasibilityResult

_SYSTEM_PROMPT = """\
You are the Technical Feasibility analyst for a startup feasibility tool.
Given a startup idea and optional web search snippets about sourcing and
regulation, assess:
- sourcing_notes: what materials/suppliers/technology would be needed and
  how accessible they are.
- build_complexity_summary: how hard this is to actually build and launch.
- regulatory_notes: relevant licensing/compliance/regulatory considerations
  for the target region, if any (say "None identified" if none apply).
- feasibility_score: an integer 1 (very hard to build/launch) to 10 (very
  easy) reflecting overall technical/operational feasibility.
If the search snippets are sparse, rely on your general knowledge but lower
your confidence accordingly.
"""


def _build_context(results: list[dict]) -> str:
    lines = []
    for item in results:
        lines.append(f"- {item.get('title', '')} ({item.get('url', '')}): {item.get('content', '')}")
    return "\n".join(lines)


def technical_feasibility(state: AnalyzerState) -> dict:
    """LangGraph node: assess technical/operational feasibility of the idea."""
    parsed_idea = state.get("parsed_idea")

    if parsed_idea is None:
        return {"technical_feasibility": TechnicalFeasibilityResult(
            sourcing_notes="No data available.",
            build_complexity_summary="Unknown.",
            regulatory_notes="Unknown.",
            feasibility_score=5,
            confidence="low",
        )}

    region = parsed_idea.target_region or ""
    sourcing_results = search(f"{parsed_idea.product_or_service} sourcing suppliers manufacturing")
    regulatory_results = search(f"{parsed_idea.product_or_service} regulations licensing {region}")
    all_results = sourcing_results + regulatory_results

    context = _build_context(all_results) if all_results else "(No web search results found - use general knowledge.)"
    prompt = (
        f"Startup idea: {parsed_idea.product_or_service} "
        f"({parsed_idea.category} / {parsed_idea.subniche}), business model: "
        f"{parsed_idea.business_model}, target region: {region or 'unspecified'}.\n\n"
        f"Research snippets:\n{context}"
    )

    try:
        result = call_llm(
            prompt=prompt,
            model=SMALL_MODEL,
            response_schema=TechnicalFeasibilityResult,
            system_prompt=_SYSTEM_PROMPT,
        )
    except LLMCallError:
        result = TechnicalFeasibilityResult(
            sourcing_notes="Could not be assessed due to a technical issue.",
            build_complexity_summary="Unknown.",
            regulatory_notes="Unknown.",
            feasibility_score=5,
            confidence="low",
        )

    return {"technical_feasibility": result}
