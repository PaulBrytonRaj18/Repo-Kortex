"""
Anthropic Claude client wrapper.

Centralizes all calls to the Anthropic API.
In Phase 2 this is used only for the connection test.
In Phase 3 this is used by the LlamaIndex query engine.
In Phase 4 this is used for streaming responses via SSE.

Always import from here — never instantiate anthropic.Anthropic()
directly in other modules. This gives you one place to:
  - Switch models
  - Add retry logic
  - Add cost tracking (Phase 6)
  - Mock in tests
"""

from __future__ import annotations

import logging
from typing import AsyncIterator, Iterator

import anthropic

from ..config import get_settings

logger = logging.getLogger(__name__)


def get_client() -> anthropic.Anthropic:
    """Return a configured Anthropic sync client."""
    settings = get_settings()
    return anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)


def get_async_client() -> anthropic.AsyncAnthropic:
    """Return a configured Anthropic async client (used in Phase 4 streaming)."""
    settings = get_settings()
    return anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)


def test_connection() -> dict:
    """
    Send a minimal test message to verify the API key works.
    Called from scripts/test_connection.py and GET /health endpoint.
    """
    try:
        client = get_client()
        settings = get_settings()
        response = client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=32,
            messages=[{"role": "user", "content": "Reply with: connection_ok"}],
        )
        text = response.content[0].text.strip()
        return {"status": "ok", "model": settings.ANTHROPIC_MODEL, "response": text}
    except anthropic.AuthenticationError:
        return {"status": "error", "reason": "Invalid API key — check ANTHROPIC_API_KEY in .env"}
    except anthropic.APIConnectionError as exc:
        return {"status": "error", "reason": f"Connection failed: {exc}"}
    except Exception as exc:
        return {"status": "error", "reason": str(exc)}


def ask(
    prompt: str,
    system: str = "You are CodeAtlas AI, a codebase intelligence assistant.",
    max_tokens: int = 2048,
) -> str:
    """
    Send a single prompt and return the full response text.
    Used in Phase 3 for non-streaming queries (e.g. intent classification).
    """
    client = get_client()
    settings = get_settings()
    response = client.messages.create(
        model=settings.ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def stream(
    prompt: str,
    system: str = "You are CodeAtlas AI, a codebase intelligence assistant.",
    max_tokens: int = 4096,
) -> Iterator[str]:
    """
    Stream a response token by token.
    Used in Phase 4 for the SSE streaming endpoint.

    Usage:
        for token in stream("What calls authenticate()?"):
            print(token, end="", flush=True)
    """
    client = get_client()
    settings = get_settings()
    with client.messages.stream(
        model=settings.ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    ) as stream_ctx:
        for text in stream_ctx.text_stream:
            yield text


async def astream(
    prompt: str,
    system: str = "You are CodeAtlas AI, a codebase intelligence assistant.",
    max_tokens: int = 4096,
) -> AsyncIterator[str]:
    """
    Async streaming version — used with FastAPI StreamingResponse in Phase 4.
    """
    client = get_async_client()
    settings = get_settings()
    async with client.messages.stream(
        model=settings.ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    ) as stream_ctx:
        async for text in stream_ctx.text_stream:
            yield text
