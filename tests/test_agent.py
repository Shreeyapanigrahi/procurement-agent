"""Offline checks of the ADK agent setup. These tests make NO Gemini or Neo4j calls.

They check what the model will be given (model name, tools, instruction) and the two
free-tier callbacks (5 s throttle and the friendly 429 / 503 replies).
"""

import asyncio
import os
import time
from typing import Optional

from google.adk.tools import FunctionTool
from google.genai import errors as genai_errors

from procurement_agent import agent as agent_module
from procurement_agent.agent import (
    INSTRUCTION,
    MODEL_BUSY_MESSAGE,
    RATE_LIMIT_MESSAGE,
    root_agent,
)

EXPECTED_TOOLS = {"find_suppliers", "get_supplier_profile", "search_documents",
                  "calculate_bulk_price", "draft_purchase_order"}


def test_root_agent_uses_model_from_environment() -> None:
    """The agent must use the model named in GEMINI_MODEL, not a hard-coded one."""
    assert root_agent.name == "procurement_agent"
    assert root_agent.model == os.environ["GEMINI_MODEL"]


def test_root_agent_has_the_five_tools_with_descriptions() -> None:
    """All five tools are registered, and each has a description (its docstring)."""
    declarations = [FunctionTool(func=f)._get_declaration() for f in root_agent.tools]
    assert {d.name for d in declarations} == EXPECTED_TOOLS
    assert all(d.description and len(d.description) > 50 for d in declarations)


def test_instruction_has_no_curly_braces_and_covers_key_rules() -> None:
    """ADK reads {name} as a state placeholder, so braces would break the instruction."""
    assert "{" not in INSTRUCTION and "}" not in INSTRUCTION
    for phrase in ("matching_suppliers", "supplier_names", "Sources:", "Sources: none",
                   "not found", "even if you called a tool to check", "on that same line",
                   "minimum order quantity", "calculate_bulk_price"):
        assert phrase in INSTRUCTION


def test_throttle_spaces_requests_apart(monkeypatch) -> None:
    """Two back-to-back model requests are held at least the minimum gap apart."""
    monkeypatch.setattr(agent_module, "MIN_SECONDS_BETWEEN_REQUESTS", 0.3)
    monkeypatch.setattr(agent_module, "_last_request_at", None)
    monkeypatch.setattr(agent_module, "_request_count", 0)
    monkeypatch.setattr(agent_module, "_total_wait_seconds", 0.0)

    async def two_requests() -> float:
        start = time.monotonic()
        assert await agent_module._throttle(None, None) is None  # None = call the model
        assert await agent_module._throttle(None, None) is None
        return time.monotonic() - start

    elapsed = asyncio.run(two_requests())
    assert elapsed >= 0.29
    assert agent_module.request_stats()["requests"] == 2


def _reply_text(error: Exception) -> Optional[str]:
    """Run the model-error callback on `error`; return its reply text, or None."""
    reply = agent_module._friendly_model_error_reply(None, None, error)
    return None if reply is None else reply.content.parts[0].text


def test_rate_limit_error_becomes_friendly_reply() -> None:
    """A 429 (as google-genai raises it) gives the rate-limit message."""
    error = genai_errors.ClientError(429, {"error": {
        "code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})
    assert _reply_text(error) == RATE_LIMIT_MESSAGE


def test_model_busy_error_becomes_friendly_reply() -> None:
    """A 503 UNAVAILABLE (google-genai ServerError) gives the model-busy message."""
    error = genai_errors.ServerError(503, {"error": {
        "code": 503, "message": "The model is currently experiencing high demand.",
        "status": "UNAVAILABLE"}})
    assert _reply_text(error) == MODEL_BUSY_MESSAGE


def test_other_errors_are_not_hidden() -> None:
    """Any other error returns None, so ADK raises it as usual (no silent failures)."""
    assert _reply_text(ValueError("boom")) is None
    assert _reply_text(genai_errors.ServerError(500, {"error": {
        "code": 500, "message": "Internal error", "status": "INTERNAL"}})) is None
