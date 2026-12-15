"""Offline tests of the chat backend helpers. They make NO Gemini and NO Neo4j calls.

They build ADK events by hand (the same shape ADK yields) and check what the UI would show,
including the friendly messages for a rate limit, a busy model and an unreachable database.
"""

from typing import Optional

import pytest
from google.adk.events import Event
from google.genai import types
from neo4j.exceptions import ServiceUnavailable

from procurement_agent import chat, db, tools
from procurement_agent.agent import MODEL_BUSY_MESSAGE, RATE_LIMIT_MESSAGE


def _call(call_id: str, name: str, args: dict) -> Event:
    """An event in which the model asks for a tool."""
    part = types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))
    return Event(author="procurement_agent", content=types.Content(role="model", parts=[part]))


def _result(call_id: str, name: str, response: dict) -> Event:
    """An event that carries a tool's result back to the model."""
    part = types.Part(function_response=types.FunctionResponse(
        id=call_id, name=name, response=response))
    return Event(author="procurement_agent", content=types.Content(role="user", parts=[part]))


def _text(text: str) -> Event:
    """An event with the model's final text."""
    return Event(author="procurement_agent",
                 content=types.Content(role="model", parts=[types.Part(text=text)]))


def test_normal_answer_collects_tool_calls_and_sources() -> None:
    """Tool name, inputs and result are matched by id; the Sources line is extracted."""
    events = [
        _call("a1", "find_suppliers", {"located_in_city": "Pune"}),
        _result("a1", "find_suppliers", {"matching_suppliers": ["Quillfern Packaging"]}),
        _text("Quillfern Packaging sells it.\nSources: Quillfern Packaging (supplier graph)"),
    ]
    turn = chat.build_turn(events)
    assert turn.kind == chat.KIND_ANSWER
    assert [c.name for c in turn.tool_calls] == ["find_suppliers"]
    assert turn.tool_calls[0].args == {"located_in_city": "Pune"}
    assert turn.tool_calls[0].result == {"matching_suppliers": ["Quillfern Packaging"]}
    assert turn.sources == "Quillfern Packaging (supplier graph)"


def test_two_calls_of_the_same_tool_get_their_own_results() -> None:
    """Matching by id keeps two calls of one tool apart."""
    events = [
        _call("a1", "calculate_bulk_price", {"sku": "A", "quantity": 1}),
        _call("a2", "calculate_bulk_price", {"sku": "B", "quantity": 2}),
        _result("a2", "calculate_bulk_price", {"total": 2}),
        _result("a1", "calculate_bulk_price", {"total": 1}),
        _text("Done.\nSources: none"),
    ]
    turn = chat.build_turn(events)
    assert [c.result["total"] for c in turn.tool_calls] == [1, 2]


def test_answer_without_tools_has_empty_panel_and_sources_none() -> None:
    """A refusal without tools gives an empty tool list; 'Sources: none' is kept."""
    turn = chat.build_turn([_text("The answer was not found in the data.\nSources: none")])
    assert turn.kind == chat.KIND_ANSWER and turn.tool_calls == []
    assert turn.sources == "none"


@pytest.mark.parametrize("text, expected", [
    ("Answer.\nSources: A, B", "A, B"),
    ("Answer.\n**Sources:** A (graph)", "A (graph)"),
    ("No sources line here.", None),
])
def test_extract_sources(text: str, expected: Optional[str]) -> None:
    """The Sources line is found with or without bold markers; missing gives None."""
    assert chat.extract_sources(text) == expected


def test_rate_limit_reply_from_agent_is_a_rate_limit_turn() -> None:
    """The exact text that agent.py returns on a 429 is shown as a rate-limit warning."""
    turn = chat.build_turn([_text(RATE_LIMIT_MESSAGE)])
    assert turn.kind == chat.KIND_RATE_LIMIT and turn.answer == RATE_LIMIT_MESSAGE


def test_busy_reply_from_agent_is_a_busy_turn() -> None:
    """The exact text that agent.py returns on a 503 is shown as a busy warning."""
    turn = chat.build_turn([_text(MODEL_BUSY_MESSAGE)])
    assert turn.kind == chat.KIND_BUSY and turn.answer == MODEL_BUSY_MESSAGE


def test_embedding_rate_limit_inside_a_tool_is_a_rate_limit_turn() -> None:
    """A tool result flagged rate_limited wins over whatever the model then writes."""
    events = [
        _call("a1", "search_documents", {"question": "returns"}),
        _result("a1", "search_documents", {"error": "limit", "rate_limited": True}),
        _text("Sorry, try later.\nSources: none"),
    ]
    assert chat.build_turn(events).kind == chat.KIND_RATE_LIMIT


def test_database_down_tool_result_gives_the_fixed_friendly_message() -> None:
    """A tool result flagged database_unavailable gives the fixed message, panel kept."""
    events = [
        _call("a1", "find_suppliers", {"located_in_city": "Pune"}),
        _result("a1", "find_suppliers", {"error": "x", "database_unavailable": True}),
        _text("The tool failed (ServiceUnavailable: some internal text)."),
    ]
    turn = chat.build_turn(events)
    assert turn.kind == chat.KIND_DATABASE_DOWN
    assert turn.answer == chat.DATABASE_DOWN_MESSAGE
    assert [c.name for c in turn.tool_calls] == ["find_suppliers"]


def test_empty_event_list_is_an_error_turn() -> None:
    """No text at all means a generic friendly error, not a blank answer."""
    assert chat.build_turn([]).kind == chat.KIND_ERROR


def test_unreachable_neo4j_makes_tools_return_database_unavailable(monkeypatch) -> None:
    """A real tool, with the database call replaced by Neo4j's own 'cannot connect' error.

    This is the error a paused Aura Free instance produces. The tool must not raise; it
    returns a dict with `database_unavailable`, which the chat turns into the fixed message.
    """
    def fail(*args, **kwargs):
        raise ServiceUnavailable("Unable to retrieve routing information")

    monkeypatch.setattr(db, "run_query", fail)
    result = tools.find_suppliers(product_keyword="box", located_in_city="Pune")
    assert result.get("database_unavailable") is True
    assert "error" in result
    events = [_call("a1", "find_suppliers", {"located_in_city": "Pune"}),
              _result("a1", "find_suppliers", result),
              _text("anything")]
    assert chat.build_turn(events).kind == chat.KIND_DATABASE_DOWN


def test_driver_is_created_with_short_retry_time(monkeypatch) -> None:
    """The driver must fail fast (not retry 30 s per query) when the database is down."""
    captured: dict = {}
    monkeypatch.setattr(db, "_driver", None)
    monkeypatch.setattr(db.GraphDatabase, "driver",
                        lambda uri, **kwargs: captured.update(kwargs) or object())
    monkeypatch.setenv("NEO4J_URI", "bolt://example.invalid:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "u")
    monkeypatch.setenv("NEO4J_PASSWORD", "p")
    db.get_driver()
    assert captured["max_transaction_retry_time"] <= 5
    monkeypatch.setattr(db, "_driver", None)  # do not leave the fake driver behind
