"""
Builds and compiles the LangGraph workflow for the Startup Idea Analyzer.

Graph shape:

    START -> idea_parser -+-> END                         (if clarification needed)
                           |
                           +-> market_viability        --+
                           +-> social_sentiment          |
                           +-> regional_pricing          +-> synthesis -> END
                           +-> technical_feasibility     |
                           +-> instagram_sentiment  -----+  (only if ENABLE_INSTAGRAM_AGENT)

`idea_parser` runs first. Right after it, a conditional edge checks
`needs_clarification` (set when the idea's target region couldn't be
determined, or parsing itself failed) - if set, the graph stops immediately
without spending any API calls on the research agents. Otherwise it fans
out to the research agents in parallel, all of which fan back in to the
single `synthesis` node once every branch has completed.
"""

from typing import Union

from langgraph.graph import END, START, StateGraph

import config
from agents.idea_parser import idea_parser
from agents.instagram_sentiment import instagram_sentiment
from agents.market_viability import market_viability
from agents.regional_pricing import regional_pricing
from agents.social_sentiment import social_sentiment
from agents.synthesis import synthesis
from agents.technical_feasibility import technical_feasibility
from graph.state import AnalyzerState
from schemas.models import FinalReport

_REQUIRED_RESEARCH_NODES = [
    "market_viability",
    "social_sentiment",
    "regional_pricing",
    "technical_feasibility",
]


class NeedsClarificationError(Exception):
    """
    Raised by `run_analysis` when the Idea Parser could not determine a
    target region (or failed outright) and the graph halted before
    running any research agents. Callers (e.g. the Streamlit UI) should
    catch this, show `.message` to the user, and let them re-submit.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def build_graph():
    """Construct and compile the LangGraph workflow. Call once per process."""
    graph = StateGraph(AnalyzerState)

    graph.add_node("idea_parser", idea_parser)
    graph.add_node("market_viability", market_viability)
    graph.add_node("social_sentiment", social_sentiment)
    graph.add_node("regional_pricing", regional_pricing)
    graph.add_node("technical_feasibility", technical_feasibility)
    graph.add_node("synthesis", synthesis)

    research_nodes = list(_REQUIRED_RESEARCH_NODES)

    # Instagram sentiment is a stretch-goal agent, only wired into the graph
    # at all when explicitly enabled via ENABLE_INSTAGRAM_AGENT.
    if config.ENABLE_INSTAGRAM_AGENT:
        graph.add_node("instagram_sentiment", instagram_sentiment)
        research_nodes.append("instagram_sentiment")

    graph.add_edge(START, "idea_parser")

    def _route_after_idea_parsing(state: AnalyzerState) -> Union[str, list[str]]:
        """
        Conditional edge run right after idea_parser. Returning a list of
        node names here fans out to all of them in parallel (LangGraph
        dispatches every returned destination within the same superstep);
        returning END halts the graph immediately for clarification.
        """
        if state.get("needs_clarification"):
            return END
        return research_nodes

    graph.add_conditional_edges("idea_parser", _route_after_idea_parsing)

    # Fan back in: every research node feeds the same synthesis node, which
    # LangGraph runs once all of them have completed (Pregel-style superstep).
    for node in research_nodes:
        graph.add_edge(node, "synthesis")

    graph.add_edge("synthesis", END)

    return graph.compile()


# Built lazily so importing this module doesn't require API keys, and so
# tests can monkeypatch agent functions before the graph wiring is built.
_compiled_graph = None


def _get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_analysis(idea_text: str) -> FinalReport:
    """
    Run the full analysis pipeline on a freeform startup idea and return
    the synthesized `FinalReport`.

    Raises `NeedsClarificationError` if the idea's target region couldn't
    be determined (or idea parsing failed outright) - the graph halts
    before running any research agents in that case.
    """
    graph = _get_compiled_graph()
    final_state: AnalyzerState = graph.invoke({"idea_text": idea_text})

    if final_state.get("needs_clarification"):
        raise NeedsClarificationError(
            final_state.get("clarification_message")
            or "Please specify a target region/city/country for this idea."
        )

    final_report = final_state.get("final_report")
    if final_report is None:
        raise RuntimeError("Analysis completed without producing a final report.")

    return final_report
