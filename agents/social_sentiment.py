"""
Social Sentiment agent.

Gathers real consumer discussion from Quora (via a Tavily `site:quora.com`
scoped search - no direct scraping) and, when enabled, Reddit (via PRAW),
then asks Groq to distill it into price expectations, common complaints,
and an overall demand signal.

Reddit is feature-flagged via `ENABLE_REDDIT_AGENT` (default off) so the
agent - and the whole pipeline - keeps working without Reddit API
credentials. When the flag is off, `clients/reddit_client.py` is simply
never called; the result is built from Quora data alone, with `confidence`
stepped down one level and a `note` explaining why, since one data source
is a weaker signal than two.
"""

import config
from clients.groq_client import LLMCallError, call_llm
from clients.reddit_client import search_posts
from clients.tavily_client import search_quora
from config import SMALL_MODEL
from graph.state import AnalyzerState
from schemas.models import SocialSentimentResult

_SYSTEM_PROMPT = """\
You are the Social Sentiment analyst for a startup feasibility tool. You are
given raw social discussion snippets (Reddit posts and/or Quora search
results) discussing a product/service idea. Distill them into:
- price_expectations: any specific numeric prices people mention paying,
  expecting to pay, or complaining about (as plain numbers, no currency
  symbols). Leave empty if none are mentioned - do not invent numbers.
- common_complaints: short phrases capturing recurring pain points/complaints.
- demand_signal_summary: a concise read on how much people seem to want/need this.
Do not invent facts not supported by the snippets; use a lower confidence
level if the snippets are thin. Leave `sources` and `note` as empty/null;
they will be filled in separately from the actual search/post results.
"""

_CONFIDENCE_STEP_DOWN = {"high": "medium", "medium": "low", "low": "low"}


def _build_reddit_context(posts: list[dict]) -> str:
    lines = []
    for post in posts:
        snippet = (post.get("selftext") or "")[:300]
        lines.append(
            f"- [Reddit r/{post.get('subreddit')}, score {post.get('score')}] "
            f"{post.get('title')}: {snippet}"
        )
    return "\n".join(lines)


def _build_quora_context(results: list[dict]) -> str:
    lines = []
    for item in results:
        lines.append(f"- [Quora] {item.get('title', '')}: {item.get('content', '')}")
    return "\n".join(lines)


def social_sentiment(state: AnalyzerState) -> dict:
    """LangGraph node: research and summarize social sentiment on pricing/demand."""
    parsed_idea = state.get("parsed_idea")

    if parsed_idea is None:
        return {"social_sentiment": SocialSentimentResult(
            demand_signal_summary="No data available.",
            confidence="low",
        )}

    query = f"{parsed_idea.product_or_service} price"

    reddit_posts: list[dict] = []
    if config.ENABLE_REDDIT_AGENT:
        reddit_posts = search_posts(query)

    quora_results = search_quora(query)

    # Note explaining a single-source result - either because Reddit is
    # disabled, or because it's enabled but simply returned nothing this run.
    if not config.ENABLE_REDDIT_AGENT:
        note = "Reddit integration is disabled (ENABLE_REDDIT_AGENT=false); this result is based on Quora data only."
    elif not reddit_posts:
        note = "No Reddit discussion could be found for this idea; this result is based on Quora data only."
    else:
        note = None

    # Only one data source contributed - the result is a weaker signal than
    # having both, so its confidence gets stepped down a level below.
    single_source = bool(note) and bool(quora_results)

    collected_sources = list(
        dict.fromkeys(
            [p.get("permalink") for p in reddit_posts if p.get("permalink")]
            + [r.get("url") for r in quora_results if r.get("url")]
        )
    )

    if not reddit_posts and not quora_results:
        result = SocialSentimentResult(
            demand_signal_summary="No social discussion could be found for this idea.",
            sources=[],
            confidence="low",
            note=note,
        )
        return {"social_sentiment": result}

    context = _build_reddit_context(reddit_posts) + "\n" + _build_quora_context(quora_results)
    prompt = (
        f"Startup idea: {parsed_idea.product_or_service} "
        f"({parsed_idea.category} / {parsed_idea.subniche}).\n\n"
        f"Social discussion snippets:\n{context}"
    )

    try:
        result = call_llm(
            prompt=prompt,
            model=SMALL_MODEL,
            response_schema=SocialSentimentResult,
            system_prompt=_SYSTEM_PROMPT,
        )
        result.sources = collected_sources
    except LLMCallError:
        result = SocialSentimentResult(
            demand_signal_summary="Discussion was found but could not be summarized due to a technical issue.",
            sources=collected_sources,
            confidence="low",
        )

    result.note = note
    if single_source:
        result.confidence = _CONFIDENCE_STEP_DOWN[result.confidence]

    return {"social_sentiment": result}
