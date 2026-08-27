"""
Thin wrapper around the Groq chat completions API.

The single entry point, `call_llm`, forces the model to answer with JSON
matching a given Pydantic schema, validates the response, and retries once
with a corrective prompt if the first attempt returns malformed/invalid
JSON. It also backs off and retries on 429 (rate limit) responses, since
Groq's free tier is rate-limited.

Callers (agents) are expected to catch `LLMCallError` and fall back to a
low-confidence default result rather than letting the whole graph crash.
"""

import time
from typing import Optional, Type, TypeVar

from groq import Groq
from pydantic import BaseModel, ValidationError

import config

T = TypeVar("T", bound=BaseModel)

_client: Optional[Groq] = None


class LLMCallError(Exception):
    """Raised when a Groq call fails outright or never yields valid JSON."""


def _get_client() -> Groq:
    """Lazily construct a single shared Groq client instance."""
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise LLMCallError("GROQ_API_KEY is not set. Add it to your .env file.")
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


def _is_rate_limit_error(exc: Exception) -> bool:
    """Best-effort detection of a 429 rate-limit error across Groq SDK versions."""
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    return "429" in str(exc) or "rate limit" in str(exc).lower()


def _chat_completion_with_backoff(model: str, messages: list[dict]) -> str:
    """
    Call Groq's chat completions endpoint, forcing JSON-object output, with
    basic retry/backoff on rate-limit (429) errors.
    """
    client = _get_client()
    last_exc: Optional[Exception] = None

    for attempt in range(1, config.HTTP_RETRY_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.2,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001 - deliberately broad, we classify below
            last_exc = exc
            if _is_rate_limit_error(exc) and attempt < config.HTTP_RETRY_ATTEMPTS:
                backoff = config.HTTP_RETRY_BACKOFF_SECONDS * attempt
                time.sleep(backoff)
                continue
            raise LLMCallError(f"Groq API call failed: {exc}") from exc

    # Should be unreachable, but keeps type checkers happy.
    raise LLMCallError(f"Groq API call failed after retries: {last_exc}")


def call_llm(
    prompt: str,
    model: str,
    response_schema: Type[T],
    system_prompt: Optional[str] = None,
) -> T:
    """
    Call Groq's chat completions API and parse/validate the response into
    `response_schema`.

    On invalid/malformed JSON, retries once with a corrective prompt that
    includes the validation error, per `config.LLM_JSON_RETRY_ATTEMPTS`.
    Raises `LLMCallError` if a valid response still isn't produced - callers
    should catch this and fall back to a low-confidence default.
    """
    schema_json = response_schema.model_json_schema()
    base_system_prompt = (
        (system_prompt + "\n\n" if system_prompt else "")
        + "You must respond with ONLY a single valid JSON object - no markdown "
        + "fences, no commentary, no explanation. The JSON object must conform "
        + f"to this JSON Schema:\n{schema_json}"
    )

    messages = [
        {"role": "system", "content": base_system_prompt},
        {"role": "user", "content": prompt},
    ]

    last_error: Optional[Exception] = None

    for attempt in range(config.LLM_JSON_RETRY_ATTEMPTS + 1):
        raw_content = _chat_completion_with_backoff(model, messages)
        try:
            return response_schema.model_validate_json(raw_content)
        except ValidationError as exc:
            last_error = exc
            if attempt < config.LLM_JSON_RETRY_ATTEMPTS:
                # Corrective follow-up: show the model what it got wrong.
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "That JSON did not match the required schema. "
                            f"Validation error: {exc}\n"
                            "Return ONLY a corrected JSON object matching the schema."
                        ),
                    }
                )
                continue

    raise LLMCallError(
        f"Model {model} failed to produce valid {response_schema.__name__} JSON "
        f"after {config.LLM_JSON_RETRY_ATTEMPTS + 1} attempt(s): {last_error}"
    )
