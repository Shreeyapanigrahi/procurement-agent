"""The ADK agent: `root_agent` = Gemini model + system instruction + the five tools.

`adk web` (run from the repo root) finds this package because it has an `agent.py`, loads
`.env`, imports `procurement_agent` and uses `root_agent`.

Free-tier protection (rate-limit plan in docs/PROGRESS.md):
- `_throttle` runs before EVERY Gemini request (also the follow-up request ADK makes after
  each tool result) and keeps at least 5 s between two requests, so at most 12 per minute
  (the free limit is 15). It also counts the requests so runs can report real numbers.
- `_friendly_model_error_reply` turns a 429 "rate limit" error or a 503 "model busy"
  error into a readable answer instead of a crash. It does not retry, because retries
  would quietly add requests.
The embedding call inside `search_documents` uses a different model with its own quota
and is not throttled here.
"""

import asyncio
import logging
import time
from typing import Optional

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.genai import types

from procurement_agent import db
from procurement_agent.tools import (
    calculate_bulk_price,
    draft_purchase_order,
    find_suppliers,
    get_supplier_profile,
    search_documents,
)

logger = logging.getLogger(__name__)

MIN_SECONDS_BETWEEN_REQUESTS = 5.0
RATE_LIMIT_MESSAGE = ("The free Gemini rate limit was reached. Please wait about 10 seconds "
                      "and ask again.")
MODEL_BUSY_MESSAGE = "The model is busy, please try again in a moment."

# Note: ADK treats text in curly braces inside `instruction` as a session-state placeholder,
# so this text must not contain any curly braces.
INSTRUCTION = """You are a procurement assistant for business buyers. You help them find
suppliers, compare prices, read supplier policies and draft purchase orders. All data is
made-up sample data; prices are in INR.

Rules:
1. Answer only from tool results, never from general knowledge. Do not invent suppliers,
   products, prices, terms or numbers.
2. For multi-part questions, call tools in sequence: for example find_suppliers, then
   search_documents for those suppliers, then calculate_bulk_price.
3. End every answer with ONE line that starts with "Sources:" and, on that same line, lists
   the suppliers and the documents (file names) you used, and whether facts came from the
   supplier graph. Do not put the sources on separate lines or in a bulleted list.
4. If the tools return nothing relevant, or the user asks for information that the tools
   do not have, say plainly that the answer was not found in the data: the answer must
   contain the words "not found". Do not guess and do not suggest suppliers that the tools
   did not return. Then end with exactly this line, even if you called a tool to check:
   Sources: none
5. If a quantity is below the minimum order quantity, say so and give the minimum.
6. Use the earlier messages of this chat for follow-ups such as "the cheapest one",
   "that product" or "draft a PO for that": reuse the supplier names and SKUs from earlier
   tool results instead of asking again.

How to use the tools:
- "Which suppliers ..." questions: use find_suppliers and answer with the full
  matching_suppliers list. The suppliers rows are cut at 10, so do not count suppliers
  from those rows.
- Payment, return, warranty or delivery terms: call search_documents ONCE, passing the
  full list of the relevant supplier names in supplier_names (taken from earlier
  find_suppliers results or the user's question). Do not call it once per supplier and do
  not call it without supplier_names. Quote numbers from the chunk text exactly.
- "Cheapest": the lowest unit_price for the same kind of product. If the chat is about a
  product (for example corrugated boxes), compare that product. Say which product you
  compared.
- Prices, totals and savings: never do arithmetic yourself; call calculate_bulk_price
  with the SKU and quantity and use its numbers.
- Purchase orders: call draft_purchase_order only when the user asks for one. You need the
  supplier, SKU, quantity and delivery city; if one is missing from the chat, ask for it.
  Show the returned po_text as written and say it is a draft that has not been sent.
- If a tool returns an error, explain it to the user in plain words. If it lists valid
  values (cities, categories, supplier names), you may retry once with the right value.
- If find_suppliers returns nothing, read its message: it says whether one retry makes
  sense (for example with a category) or whether the answer is simply not found.
"""

# Throttle state, shared by every chat in this process.
_last_request_at: Optional[float] = None
_request_count = 0
_total_wait_seconds = 0.0


async def _throttle(callback_context: CallbackContext,
                    llm_request: LlmRequest) -> Optional[LlmResponse]:
    """Wait so that two Gemini requests are at least 5 s apart, then count the request.

    ADK calls this before every model request. Returning None means "go ahead and call
    the model". The next free time slot is reserved before sleeping (no `await` between
    reading and writing it), so two chats running at once cannot take the same slot.
    """
    global _last_request_at, _request_count, _total_wait_seconds
    now = time.monotonic()
    slot = now if _last_request_at is None else max(
        now, _last_request_at + MIN_SECONDS_BETWEEN_REQUESTS)
    _last_request_at = slot
    wait = slot - now
    if wait > 0:
        _total_wait_seconds += wait
        await asyncio.sleep(wait)
    _request_count += 1
    logger.info("Gemini request #%d (waited %.1f s)", _request_count, wait)
    return None


def _is_rate_limit(error: Exception) -> bool:
    """True if the error is Gemini's 429 / RESOURCE_EXHAUSTED rate-limit error.

    ADK re-raises a 429 as its own `_ResourceExhaustedError` (a google-genai `ClientError`),
    which keeps `code` = 429.
    """
    return getattr(error, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(error)


def _is_model_busy(error: Exception) -> bool:
    """True if the error is Gemini's 503 / UNAVAILABLE "high demand" error.

    google-genai raises it as `errors.ServerError` with `code` = 503 and `status` =
    "UNAVAILABLE"; ADK passes it on unchanged.
    """
    return getattr(error, "code", None) == 503 or getattr(error, "status", None) == "UNAVAILABLE"


def _friendly_model_error_reply(callback_context: CallbackContext, llm_request: LlmRequest,
                                error: Exception) -> Optional[LlmResponse]:
    """On a rate-limit (429) or model-busy (503) error, answer with a friendly message.

    Any other error returns None, so ADK raises it as usual. Nothing is retried.
    """
    if _is_rate_limit(error):
        logger.warning("Gemini rate limit reached (429).")
        message = RATE_LIMIT_MESSAGE
    elif _is_model_busy(error):
        logger.warning("Gemini model busy (503 UNAVAILABLE).")
        message = MODEL_BUSY_MESSAGE
    else:
        return None
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=message)]))


def request_stats() -> dict:
    """Return how many Gemini model requests this process made and how long it waited."""
    return {"requests": _request_count, "throttle_wait_seconds": round(_total_wait_seconds, 1)}


root_agent = Agent(
    name="procurement_agent",
    model=db.get_env("GEMINI_MODEL"),
    description="Finds suppliers, compares prices, reads supplier policies and drafts "
                "purchase orders from a procurement knowledge graph.",
    instruction=INSTRUCTION,
    tools=[find_suppliers, get_supplier_profile, search_documents,
           calculate_bulk_price, draft_purchase_order],
    before_model_callback=_throttle,
    on_model_error_callback=_friendly_model_error_reply,
)
