"""Chat backend for the Streamlit UI: runs the ADK agent and collects what it did.

Why this file exists: the Streamlit page should only draw things. Running the agent and
turning ADK events into a simple `Turn` (answer text + tool calls + sources) lives here, so
it can be tested without a browser and without calling Gemini.

Streamlit re-runs the whole page script on every click. An ADK runner uses async code and
caches an HTTP client tied to one event loop, so `AgentBackend` keeps ONE event loop alive
in a background thread and sends every question to it. The in-memory session store lives
in the same backend, so each browser tab keeps its chat history between questions.

The free-tier throttle and the 429 / 503 replies are NOT repeated here: they live in
`agent.py` and are applied to every Gemini request automatically.

Two protections for the public link (Step 9):
- `DatabaseCheck`: the page checks Neo4j BEFORE sending a question to the agent, so a
  paused Aura Free instance costs 0 Gemini requests.
- `MAX_MODEL_CALLS_PER_QUESTION`: ADK stops a question after that many model requests
  (the same `RunConfig.max_llm_calls` setting the evaluation used).
"""

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.events import Event
from google.adk.runners import InMemoryRunner
from google.genai import types

from procurement_agent import db
from procurement_agent.agent import MODEL_BUSY_MESSAGE, RATE_LIMIT_MESSAGE, root_agent

logger = logging.getLogger(__name__)

APP_NAME = "procurement_ui"
MAX_QUESTIONS_PER_SESSION = 10
MAX_MODEL_CALLS_PER_QUESTION = 8  # same cap as eval/run_eval.py
DB_CHECK_CACHE_SECONDS = 60.0  # a successful database check is trusted for this long

DATABASE_DOWN_MESSAGE = ("The supplier database is not reachable right now. The free "
                         "database may be paused or restarting. Please try again in a "
                         "minute.")
GENERIC_ERROR_MESSAGE = "Something went wrong while answering. Please try again."
STEP_LIMIT_MESSAGE = ("This question needed too many steps, so it was stopped to protect the "
                      "free Gemini quota. Please ask a shorter or more specific question.")
LIMIT_REACHED_MESSAGE = (f"You have reached the limit of {MAX_QUESTIONS_PER_SESSION} "
                         "questions for this chat, which protects the free Gemini quota. "
                         "Click \"New chat\" to start again.")

# Turn kinds. The UI shows "answer" normally and every other kind as a warning.
KIND_ANSWER = "answer"
KIND_RATE_LIMIT = "rate_limit"
KIND_BUSY = "busy"
KIND_DATABASE_DOWN = "database_down"
KIND_ERROR = "error"


@dataclass
class ToolCall:
    """One tool the agent called: its name, the arguments it sent and what came back."""

    name: str
    args: dict[str, Any]
    result: Optional[dict[str, Any]] = None


@dataclass
class Turn:
    """Everything the UI needs to show for one question."""

    kind: str
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    sources: Optional[str] = None


def extract_sources(answer: str) -> Optional[str]:
    """Return the text after "Sources:" from the answer's last "Sources:" line, if any."""
    for line in reversed(answer.splitlines()):
        stripped = line.strip().lstrip("*_ ").strip()
        if stripped.lower().startswith("sources:"):
            return stripped[len("sources:"):].strip().strip("*_ ").strip()
    return None


def build_turn(events: list[Event]) -> Turn:
    """Turn the ADK events of one question into a `Turn`.

    Tool calls and results are matched by their id (ADK gives each call an id). The answer
    is the text of the last non-tool event. The kind is decided from the facts: a tool
    result that says the database is down or the rate limit was hit wins over the model's
    own wording; the two friendly texts from `agent.py` are recognised by their exact text.
    """
    calls: dict[str, ToolCall] = {}
    order: list[ToolCall] = []
    answer = ""
    for event in events:
        for call in event.get_function_calls():
            tool_call = ToolCall(name=call.name or "?", args=dict(call.args or {}))
            order.append(tool_call)
            calls[call.id or f"{call.name}#{len(order)}"] = tool_call
        for response in event.get_function_responses():
            target = calls.get(response.id or "")
            if target is None:  # no id match: use the oldest call of that name without result
                target = next((c for c in order
                               if c.name == response.name and c.result is None), None)
            if target is not None:
                target.result = dict(response.response or {})
        if event.content and event.content.parts and not event.get_function_calls() \
                and not event.get_function_responses():
            text = "".join(p.text for p in event.content.parts if p.text and not p.thought)
            if text.strip():
                answer = text.strip()

    results = [c.result for c in order if c.result]
    if any(r.get("database_unavailable") for r in results):
        return Turn(KIND_DATABASE_DOWN, DATABASE_DOWN_MESSAGE, order, None)
    if any(r.get("rate_limited") for r in results) or answer == RATE_LIMIT_MESSAGE:
        return Turn(KIND_RATE_LIMIT, RATE_LIMIT_MESSAGE, order, None)
    if answer == MODEL_BUSY_MESSAGE:
        return Turn(KIND_BUSY, MODEL_BUSY_MESSAGE, order, None)
    if not answer:
        return Turn(KIND_ERROR, GENERIC_ERROR_MESSAGE, order, None)
    return Turn(KIND_ANSWER, answer, order, extract_sources(answer))


class DatabaseCheck:
    """Checks that Neo4j answers, without any Gemini request.

    A successful check is remembered for `cache_seconds`, so most questions skip the extra
    round trip. A failed check is NOT remembered: the next question checks again, so the
    app works again as soon as the Aura instance is resumed.
    """

    def __init__(self, cache_seconds: float = DB_CHECK_CACHE_SECONDS) -> None:
        self._cache_seconds = cache_seconds
        self._last_ok: Optional[float] = None

    def is_reachable(self) -> bool:
        """Return True if Neo4j accepted a connection recently or accepts one now."""
        now = time.monotonic()
        if self._last_ok is not None and now - self._last_ok < self._cache_seconds:
            return True
        try:
            db.get_driver().verify_connectivity()
        except Exception as exc:  # noqa: BLE001 - any failure means "not reachable"
            # Log only the error type: the message could contain the database address.
            logger.warning("Neo4j is not reachable (%s)", type(exc).__name__)
            self._last_ok = None
            return False
        self._last_ok = now
        return True


class AgentBackend:
    """Runs `root_agent` for many chats on one background event loop."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="agent-loop", daemon=True).start()
        self._runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
        self._database_check = DatabaseCheck()

    def database_is_reachable(self) -> bool:
        """Check Neo4j before a question is sent to the agent (0 Gemini requests)."""
        return self._database_check.is_reachable()

    def _run(self, coroutine: Any) -> Any:
        """Run a coroutine on the background loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    def new_session(self) -> str:
        """Create an empty chat session and return its id."""
        session_id = str(uuid.uuid4())
        self._run(self._runner.session_service.create_session(
            app_name=APP_NAME, user_id=session_id, session_id=session_id))
        return session_id

    def delete_session(self, session_id: str) -> None:
        """Forget a chat session (frees memory). Never raises."""
        try:
            self._run(self._runner.session_service.delete_session(
                app_name=APP_NAME, user_id=session_id, session_id=session_id))
        except Exception:  # noqa: BLE001 - cleanup must not break the UI
            logger.warning("Could not delete session", exc_info=True)

    def ask(self, session_id: str, question: str) -> Turn:
        """Send one question to the agent and return what it did. Never raises."""
        try:
            return self._run(self._ask(session_id, question))
        except Exception:  # noqa: BLE001 - the user should see a message, not a stack trace
            logger.exception("The agent run failed")
            return Turn(KIND_ERROR, GENERIC_ERROR_MESSAGE)

    async def _ask(self, session_id: str, question: str) -> Turn:
        """Run the agent for one question and collect all its events.

        ADK raises `LlmCallsLimitExceededError` when the question would need more than
        MAX_MODEL_CALLS_PER_QUESTION model requests; the user then gets a friendly message
        and the panel still shows the tools that ran.
        """
        message = types.Content(role="user", parts=[types.Part(text=question)])
        events: list[Event] = []
        try:
            async for event in self._runner.run_async(
                    user_id=session_id, session_id=session_id, new_message=message,
                    run_config=RunConfig(max_llm_calls=MAX_MODEL_CALLS_PER_QUESTION)):
                events.append(event)
        except LlmCallsLimitExceededError:
            logger.warning("Question stopped after %s model requests",
                           MAX_MODEL_CALLS_PER_QUESTION)
            return Turn(KIND_ERROR, STEP_LIMIT_MESSAGE, build_turn(events).tool_calls)
        return build_turn(events)
