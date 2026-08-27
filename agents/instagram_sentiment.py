"""
Instagram Sentiment agent (OPTIONAL / stretch goal).

Feature-flagged off by default via `ENABLE_INSTAGRAM_AGENT` in `.env`. When
enabled, scrapes recent hashtag posts via Apify and summarizes them with
Groq into an `InstagramSentimentResult`, following the same shape as the
Social Sentiment agent.

This agent must NEVER block or break the graph: if the flag is off, if
Apify is unconfigured, or if anything fails, it returns a harmless
low-confidence result instead of raising.
"""

import config
from clients.apify_client import get_instagram_posts
from clients.groq_client import LLMCallError, call_llm
from config import SMALL_MODEL
from graph.state import AnalyzerState
from schemas.models import InstagramSentimentResult

_SYSTEM_PROMPT = """\
You are a Social Sentiment analyst focused on Instagram. You are given raw
Instagram post captions (with like/comment counts) discussing a product or
niche. Distill them into:
- price_expectations: any specific numeric prices mentioned, as plain
  numbers with no currency symbols. Leave empty if none are mentioned.
- common_complaints: short phrases capturing recurring pain points.
- demand_signal_summary: a concise read on engagement/demand.
Do not invent facts not supported by the captions; use a lower confidence
level if the data is thin. Leave `sources` as an empty list; it will be
filled in separately from the actual post results.
"""


def _disabled_result(message: str) -> dict:
    return {
        "instagram_sentiment": InstagramSentimentResult(
            demand_signal_summary=message,
            confidence="low",
        )
    }


def _build_context(posts: list[dict]) -> str:
    lines = []
    for post in posts:
        caption = (post.get("caption") or "")[:300]
        likes = post.get("likesCount", "?")
        comments = post.get("commentsCount", "?")
        lines.append(f"- [{likes} likes, {comments} comments] {caption}")
    return "\n".join(lines)


def instagram_sentiment(state: AnalyzerState) -> dict:
    """LangGraph node: research and summarize Instagram sentiment (optional)."""
    if not config.ENABLE_INSTAGRAM_AGENT:
        return _disabled_result("Instagram sentiment agent is disabled (ENABLE_INSTAGRAM_AGENT=false).")

    parsed_idea = state.get("parsed_idea")
    if parsed_idea is None:
        return _disabled_result("No parsed idea available.")

    hashtag = parsed_idea.subniche.replace(" ", "").lower() or parsed_idea.category.replace(" ", "").lower()

    try:
        posts = get_instagram_posts(hashtag)
    except Exception:  # noqa: BLE001 - optional integration must never crash the graph
        posts = []

    if not posts:
        return _disabled_result("No Instagram data could be found for this idea.")

    collected_sources = list(dict.fromkeys(post.get("url") for post in posts if post.get("url")))

    context = _build_context(posts)
    prompt = (
        f"Product/niche: {parsed_idea.product_or_service} ({parsed_idea.subniche}).\n\n"
        f"Instagram post captions:\n{context}"
    )

    try:
        result = call_llm(
            prompt=prompt,
            model=SMALL_MODEL,
            response_schema=InstagramSentimentResult,
            system_prompt=_SYSTEM_PROMPT,
        )
        result.sources = collected_sources
    except LLMCallError:
        result = InstagramSentimentResult(
            demand_signal_summary="Instagram data was found but could not be summarized due to a technical issue.",
            sources=collected_sources,
            confidence="low",
        )

    return {"instagram_sentiment": result}
