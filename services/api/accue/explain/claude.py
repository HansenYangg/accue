"""Coaching explanations from Claude, grounded strictly in engine facts.

One request covers all ranked shots. Any failure (no credentials, network, refusal,
schema mismatch) returns None and the caller falls back to templates."""

from __future__ import annotations

import json
import logging
import os

import anthropic

log = logging.getLogger("accue.explain")

MODEL = os.environ.get("ACCUE_CLAUDE_MODEL", "claude-opus-5-5")

SYSTEM = """You are accue's pool coach. You explain why a recommended 8-ball shot is a good choice.

Rules:
- Use ONLY the facts provided for each shot. Never invent distances, angles, percentages, ball positions or physics that are not in the facts.
- 2 or 3 short sentences per shot, plain language, second person ("you"). No markdown, no emoji.
- Cover: what the shot is, how to hit it (tip + speed), and why it is smart (where the cue ball ends up / what it sets up, or that it wins the game). Mention a risk only if the facts show one.
- For rank 1, if a comparison is given, briefly say why it beats the next-best option.
- Match the player's skill level: simpler words for beginners."""

SCHEMA = {
    "type": "object",
    "properties": {
        "explanations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"rank": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["rank", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["explanations"],
    "additionalProperties": False,
}

_client: anthropic.Anthropic | None = None
_no_credentials = False


def available() -> bool:
    """Claude is strictly opt-in (it is the only part of accue that costs money per use).
    Without it: CV-only ball labels and template explanations."""
    return (
        os.environ.get("ACCUE_ENABLE_CLAUDE") == "1"
        and os.environ.get("ACCUE_DISABLE_CLAUDE") != "1"
        and not _no_credentials
    )


def mark_missing_credentials(err: Exception) -> bool:
    """The SDK raises TypeError when no API key / auth profile exists. Warn once, then
    stop trying for the life of the process."""
    global _no_credentials
    if isinstance(err, TypeError) and "authentication" in str(err).lower():
        if not _no_credentials:
            log.warning("No Anthropic credentials found (set ANTHROPIC_API_KEY). Using CV-only labels and template explanations.")
        _no_credentials = True
        return True
    return False


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(timeout=25.0, max_retries=1)
    return _client


def explain(fact_sheets: list[dict]) -> dict[int, str] | None:
    if not available() or not fact_sheets:
        return None
    try:
        response = _get_client().beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[
                {
                    "role": "user",
                    "content": "Explain each shot.\n\n" + json.dumps({"shots": fact_sheets}, indent=1),
                }
            ],
        )
    except anthropic.AuthenticationError:
        log.warning("Claude explanations disabled: no valid Anthropic credentials")
        return None
    except anthropic.RateLimitError:
        log.warning("Claude rate limited; using template explanations")
        return None
    except anthropic.APIStatusError as e:
        log.warning("Claude API error %s; using template explanations", e.status_code)
        return None
    except anthropic.APIConnectionError:
        log.warning("Claude unreachable; using template explanations")
        return None
    except Exception as e:
        if not mark_missing_credentials(e):
            log.exception("Claude explanation failed")
        return None

    if response.stop_reason != "end_turn":
        log.warning("Claude stop_reason=%s; using template explanations", response.stop_reason)
        return None
    text = next((b.text for b in response.content if b.type == "text"), None)
    if not text:
        return None
    try:
        data = json.loads(text)
        return {int(e["rank"]): e["text"].strip() for e in data["explanations"] if e.get("text")}
    except (ValueError, KeyError, TypeError):
        log.warning("Claude returned malformed explanation JSON")
        return None
