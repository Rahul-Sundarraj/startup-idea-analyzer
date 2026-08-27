"""
Thin wrapper around PRAW (the official Reddit API client), used to collect
Reddit discussion for social sentiment analysis.
"""

import time
from typing import Optional

import praw

import config

_client: Optional[praw.Reddit] = None


class RedditSearchError(Exception):
    """Raised when a Reddit search fails outright after retries."""


def _get_client() -> praw.Reddit:
    global _client
    if _client is None:
        if not (config.REDDIT_CLIENT_ID and config.REDDIT_CLIENT_SECRET):
            raise RedditSearchError(
                "REDDIT_CLIENT_ID/REDDIT_CLIENT_SECRET are not set. Add them to your .env file."
            )
        _client = praw.Reddit(
            client_id=config.REDDIT_CLIENT_ID,
            client_secret=config.REDDIT_CLIENT_SECRET,
            user_agent=config.REDDIT_USER_AGENT,
        )
        _client.read_only = True
    return _client


def search_posts(
    query: str, subreddit: str = "all", limit: int = 10, time_filter: str = "year"
) -> list[dict]:
    """
    Search Reddit (default: all of Reddit) for a query and return a list of
    dicts with "title", "selftext", "score", "permalink", "subreddit" keys.

    Returns an empty list (rather than raising) on failure, so a single
    Reddit outage/misconfiguration doesn't crash the whole agent.
    """
    for attempt in range(1, config.HTTP_RETRY_ATTEMPTS + 1):
        try:
            client = _get_client()
            results = []
            for submission in client.subreddit(subreddit).search(
                query, limit=limit, time_filter=time_filter
            ):
                results.append(
                    {
                        "title": submission.title,
                        "selftext": submission.selftext,
                        "score": submission.score,
                        "permalink": f"https://reddit.com{submission.permalink}",
                        "subreddit": str(submission.subreddit),
                    }
                )
            return results
        except Exception as exc:  # noqa: BLE001
            if "429" in str(exc) and attempt < config.HTTP_RETRY_ATTEMPTS:
                time.sleep(config.HTTP_RETRY_BACKOFF_SECONDS * attempt)
                continue
            return []

    return []
