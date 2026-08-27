"""
Thin wrapper around Apify, used only by the optional Instagram Sentiment
agent (feature-flagged via ENABLE_INSTAGRAM_AGENT).

This client is designed to fail soft: if the feature flag is off, the
token is missing, or the actor run fails for any reason, it returns an
empty list rather than raising - the Instagram agent must never block or
break the rest of the graph.
"""

from typing import Optional

import config

# Public Apify actor for scraping Instagram hashtag posts. Kept as a
# constant so it's easy to swap if a different actor is preferred.
INSTAGRAM_HASHTAG_ACTOR = "apify/instagram-hashtag-scraper"


def get_instagram_posts(hashtag: str, limit: int = 20) -> list[dict]:
    """
    Fetch recent Instagram posts for a hashtag via an Apify actor run.

    Returns a list of dicts (raw Apify dataset items, typically containing
    "caption", "likesCount", "commentsCount", "url", etc.). Returns an
    empty list if the feature is disabled, unconfigured, or the run fails.
    """
    if not config.ENABLE_INSTAGRAM_AGENT:
        return []
    if not config.APIFY_API_TOKEN:
        return []

    try:
        # Imported lazily so the `apify-client` dependency is only required
        # when this optional feature is actually used.
        from apify_client import ApifyClient

        client = ApifyClient(config.APIFY_API_TOKEN)
        run_input = {
            "hashtags": [hashtag.lstrip("#")],
            "resultsLimit": limit,
        }
        run = client.actor(INSTAGRAM_HASHTAG_ACTOR).call(run_input=run_input)
        dataset_id = run.get("defaultDatasetId")
        if not dataset_id:
            return []

        items = list(client.dataset(dataset_id).iterate_items())
        return items
    except Exception:  # noqa: BLE001 - optional integration must never crash the graph
        return []
