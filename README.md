# Startup Idea Analyzer

An agentic AI system that takes a freeform startup idea and returns a structured
feasibility report covering **market viability**, **technical feasibility**,
**social sentiment on pricing**, and a **region-specific price recommendation**.

You type something like:

> A subscription cold-pressed juice delivery service in Austin, Texas.

...and get back a report with a market summary, a technical feasibility
assessment, a comparison of what people say they'd pay vs. what the market
actually charges, a recommended price band, and an overall feasibility verdict
(Highly Feasible / Feasible with Caveats / Not Recommended) - every claim
backed by cited sources.

## What it does

1. **Parses** your idea into structured fields (category, subniche, business
   model, target region). If you didn't specify a region, it stops and asks
   you to add one - it never assumes a default market.
2. **Researches in parallel**, once a region is known:
   - Market size, growth trend, and competitors (web search)
   - Real-world prices for the product/service in that region (Google Shopping)
   - Social sentiment and price expectations from Quora discussion (and
     Reddit too, if you've enabled it - see below)
   - Technical/operational feasibility (sourcing, build complexity, regulation)
   - *(optional)* Instagram sentiment, if enabled
3. **Synthesizes** everything - combining social price expectations and actual
   market prices with Pandas (median/IQR) - into one final report with a
   verdict and a recommended price band.

## Architecture

```
                              ┌───────────────┐
                     ┌───────►│ idea_parser   │
   Streamlit UI      │        └───────┬───────┘
  (idea text input)──┘                │
                            needs_clarification?
                          ┌────────────┴────────────┐
                        yes│                         │no
                          ▼                          ▼
                  ┌───────────────┐     ┌────────────────────────────┐
                  │ STOP - return │     │        fan out (parallel)   │
                  │ clarification │     ├─────────────┬───────────────┤
                  │   message     │     ▼             ▼               ▼
                  └───────────────┘ market_       social_        regional_
                                     viability     sentiment      pricing
                                     (Tavily)     (Reddit+Quora)  (SerpAPI)
                                        │             │               │
                                        │        technical_        (Instagram,
                                        │        feasibility       if enabled)
                                        │           (Tavily)           │
                                        └──────┬──────┴───────┬────────┘
                                               ▼   fan in      ▼
                                          ┌───────────────────────┐
                                          │      synthesis        │
                                          │ (Pandas median/IQR +  │
                                          │  Groq 70B reasoning)  │
                                          └───────────┬───────────┘
                                                       ▼
                                               FinalReport → UI
```

Orchestrated with **LangGraph**: `idea_parser` fans out to four (or five)
research agents that run in parallel, then all fan back into a single
`synthesis` node.

## Tech stack

| Purpose | Tool |
|---|---|
| Orchestration | LangGraph |
| LLM provider | Groq (`llama-3.1-8b-instant` for research agents, `llama-3.3-70b-versatile` for synthesis) |
| General web search | Tavily |
| Regional pricing | SerpAPI (Google Shopping) |
| Reddit sentiment | PRAW (official Reddit API), optional, feature-flagged off by default |
| Quora sentiment | Tavily, scoped with `site:quora.com` (no scraping) |
| Instagram sentiment | Apify (optional, feature-flagged off by default) |
| Structured outputs | Pydantic v2 |
| Price stats | Pandas |
| Config/secrets | python-dotenv |
| UI | Streamlit |

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <this-repo-url>
cd startup-idea-analyzer
python -m venv venv
```

Activate it:
- macOS/Linux: `source venv/bin/activate`
- Windows: `venv\Scripts\activate`

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your API keys

```bash
cp .env.example .env
```

Then fill in `.env` with your keys (see below for where to get each one).
The app will still run with some keys missing - individual agents fall back
to a low-confidence result instead of crashing - but you'll get a much
richer report with all of them set.

### 4. Run it

```bash
streamlit run app.py
```

## Getting each API key

| Key | Where to get it |
|---|---|
| `GROQ_API_KEY` | Sign up at [console.groq.com](https://console.groq.com), then create a key under **API Keys**. |
| `TAVILY_API_KEY` | Sign up at [tavily.com](https://tavily.com) - the free tier includes an API key on your dashboard. |
| `SERPAPI_API_KEY` | Sign up at [serpapi.com](https://serpapi.com) and copy your key from the dashboard. |
| `ENABLE_REDDIT_AGENT` | Set to `true` to turn on Reddit sentiment (requires the three Reddit keys below). **Defaults to `false`** - see the note below. |
| `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | Log into Reddit, go to [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps), click **create another app...**, choose type **script**. The client ID is the string under the app name; the secret is labeled "secret". Only needed if you enable the Reddit agent. |
| `REDDIT_USER_AGENT` | Any descriptive string, e.g. `startup-idea-analyzer/0.1 by <your-reddit-username>`. |
| `APIFY_API_TOKEN` | Sign up at [apify.com](https://apify.com), then find your token under **Settings → Integrations**. Only needed if you enable the Instagram agent. |
| `ENABLE_INSTAGRAM_AGENT` | Set to `true` to turn on the optional Instagram sentiment agent (requires `APIFY_API_TOKEN`). Defaults to `false`. |

> **Reddit integration is currently disabled by default** (`ENABLE_REDDIT_AGENT=false`)
> so the app works out of the box even without Reddit API credentials. While
> it's off, the Social Sentiment agent runs on Quora data alone and steps its
> `confidence` down one level to reflect the weaker single-source signal. Once
> you've registered a Reddit app and set `ENABLE_REDDIT_AGENT=true` plus the
> three `REDDIT_*` keys above, it automatically resumes combining Reddit and
> Quora data - no other code changes needed.

## Running tests

All tests mock external API calls, so they run without any keys configured:

```bash
pytest
```

## Project structure

```
startup-idea-analyzer/
├── app.py                     # Streamlit entry point
├── config.py                  # Loads .env, exposes model name constants
├── graph/
│   ├── state.py                # Shared LangGraph state
│   └── workflow.py             # Builds/compiles the graph, run_analysis()
├── agents/                     # One module per LangGraph node
├── schemas/models.py           # Pydantic v2 models for every agent + FinalReport
├── clients/                    # Thin wrappers around Groq/Tavily/SerpAPI/Reddit/Apify
└── tests/                      # Mocked smoke tests, no live keys required
```

## Known limitations

- **Free-tier rate limits.** Groq, Tavily, and SerpAPI free tiers are
  rate-limited; the client wrappers retry with backoff on 429s, but heavy
  usage can still exhaust a free-tier quota mid-run.
- **Price extraction is heuristic.** Prices are parsed out of shopping
  listings and social text with regex/LLM extraction - unusual formatting
  (bundle pricing, subscription tiers, non-Latin currency symbols) can be
  missed or misread.
- **English-centric search.** Web/Reddit/Quora search queries are built in
  English, so sentiment for non-English-speaking regions may be sparse.
- **No persistence.** Each analysis is a one-shot run; nothing is cached or
  stored between sessions - re-running the same idea re-spends API calls.
- **Instagram agent is a stretch goal.** It depends on a public Apify actor
  scraping hashtag pages, which can be slower, less reliable, and more
  prone to breaking than the other data sources - hence it's off by default.
- **LLM-authored narrative fields** (market/technical summaries, verdict)
  are only as good as the search snippets they're grounded in; thin search
  results are reflected as lower confidence but the summaries can still be
  generic when data is scarce.
