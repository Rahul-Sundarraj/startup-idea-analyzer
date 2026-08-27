"""
Central configuration for the Startup Idea Analyzer.

Loads secrets/config from a `.env` file (via python-dotenv) and exposes
model-name constants in one place so they're easy to update if Groq
changes its model lineup.

Never hardcode API keys anywhere else in the codebase — always import
them from here.
"""

import os

from dotenv import load_dotenv

# Load variables from .env into the process environment.
load_dotenv()


# ---------------------------------------------------------------------------
# Groq model names
# ---------------------------------------------------------------------------
# Small/fast model used by most agents (parsing, extraction, summarization).
# NOTE: originally "llama-3.1-8b-instant", but Groq has since retired that
# model from its lineup (confirmed via a live models.list() call against
# this project's key on 2026-08-28) - swapped for the closest current
# fast/small equivalent. Update here if Groq's lineup changes again.
SMALL_MODEL = "openai/gpt-oss-20b"

# Larger model reserved for the final Synthesis agent, which reasons over
# every upstream agent's output at once and needs more capability.
# NOTE: originally "llama-3.3-70b-versatile", retired for the same reason
# as SMALL_MODEL above - swapped for the larger model in the same family.
SYNTHESIS_MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------------------
# API keys / secrets (all read from environment, never hardcoded)
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "")

REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "startup-idea-analyzer/0.1")

APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN", "")


def _env_flag(name: str, default: str = "false") -> bool:
    """Parse a boolean-ish env var ("true"/"1"/"yes", case-insensitive)."""
    return os.getenv(name, default).strip().lower() in ("true", "1", "yes")


# Feature flag: Reddit sentiment is OFF by default so the app still works
# without Reddit API credentials (e.g. while waiting on Reddit's app
# registration). When off, the Social Sentiment agent runs on Quora data
# alone instead of calling clients/reddit_client.py.
ENABLE_REDDIT_AGENT = _env_flag("ENABLE_REDDIT_AGENT")

# Feature flag: Instagram sentiment agent is a stretch goal and is OFF by
# default.
ENABLE_INSTAGRAM_AGENT = _env_flag("ENABLE_INSTAGRAM_AGENT")


# ---------------------------------------------------------------------------
# Misc tunables
# ---------------------------------------------------------------------------
# Number of times an agent will retry a Groq call after a JSON/validation
# failure before falling back to a low-confidence default result.
LLM_JSON_RETRY_ATTEMPTS = 1

# Basic retry/backoff settings for rate-limited APIs (Groq, Tavily, SerpAPI).
HTTP_RETRY_ATTEMPTS = 3
HTTP_RETRY_BACKOFF_SECONDS = 2.0
