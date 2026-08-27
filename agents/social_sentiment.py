"""
Social Sentiment agent.

Gathers real consumer discussion from Reddit (via PRAW) and Quora (via a
Tavily `site:quora.com` scoped search - no direct scraping), then asks
Groq to distill it into price expectations, common complaints, and an
overall demand signal.
"""

from clients.groq_client import LLMCallError, call_llm
from clients.reddit_client import search_posts
from clients.tavily_client import search_quora
from config import SMALL_MODEL
from graph.state import AnalyzerState
from schemas.models import SocialSentimentResult

_SYSTEM_PROMPT = """\
You are the Social Sentiment analyst for a startup feasibility tool. You are
given raw Reddit posts and Quora search snippets discussing a product/service
idea. Distill them into:
- price_expectations: any specific numeric prices people mention paying,
  expecting to pay, or complaining about (as plain numbers, no currency
  symbols). Leave empty if none are mentioned - do not invent numbers.
- common_complaints: short phrases capturing recurring pain points/complaints.
- demand_signal_summary: a concise read on how much people seem to want/need this.
Do not invent facts not supported by the snippets; use a lower confidence
level if the snippets are thin. Leave `sources` as an empty list; it will be
filled in separately from the actual search/post results.
"""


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

    reddit_posts = search_posts(query)
    quora_results = search_quora(query)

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

    return {"social_sentiment": result}
