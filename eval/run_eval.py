"""Run the frozen evaluation set through the agent ONCE and save every answer to disk.

This is the only evaluation script that calls Gemini. Scoring is done afterwards, offline,
by eval/score.py on the saved files, so the agent is never re-run just to score it.

Free-tier rules this script follows (docs/PROGRESS.md, rate-limit plan):
- The 5 s gap between ANY two Gemini model requests is enforced by `_throttle` in
  procurement_agent/agent.py, which ADK calls before every model request. The gap also
  holds between questions, because the throttle remembers the last request time.
- Each question may make at most MAX_MODEL_CALLS_PER_QUESTION model requests; ADK itself
  stops the question beyond that (RunConfig.max_llm_calls).
- Before starting a question the script checks that even the worst case for that question
  stays under the run's cap, so this process can never exceed `--cap` model requests.
- Questions run one at a time in a fresh session each (single-turn).
- Every answer is saved as soon as it arrives. A re-run of the same command skips saved
  answers, so an interrupted run resumes instead of restarting.
- A 429 (rate limit), a 503 (model busy) or an unreachable database means "not run", never
  "wrong": that question is NOT saved, the run stops, and the same command resumes it later.
- Every attempt (saved or not) is appended to attempts.jsonl with its request counts, so
  the reported totals include requests spent on attempts that were not saved.

Usage:
    python eval/run_eval.py run1 --dry-run   # what would run and the request budget (0 calls)
    python eval/run_eval.py run1             # run or resume run1
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from google.adk.agents.invocation_context import LlmCallsLimitExceededError  # noqa: E402
from google.adk.agents.run_config import RunConfig  # noqa: E402
from google.adk.evaluation.eval_set import EvalSet  # noqa: E402
from google.adk.evaluation.evaluation_generator import EvaluationGenerator  # noqa: E402
from google.adk.events import Event  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

EVALSET_PATH = ROOT / "eval" / "procurement.evalset.json"
ANSWER_KEY_PATH = ROOT / "eval" / "answer_key.json"
RESULTS_DIR = ROOT / "eval" / "results"
APP_NAME = "procurement_agent"
USER_ID = "eval"

MAX_MODEL_CALLS_PER_QUESTION = 8  # ADK stops a question that needs more than this
DEFAULT_RUN_CAP = 100  # model requests this process may make at most
MAX_EMBEDDINGS_PER_RUN = 30  # stop starting new questions once this many were used

# build_turn kinds that mean "the infrastructure failed", not "the agent was wrong".
NOT_RUN_KINDS = {"rate_limit", "busy", "database_down"}


# ---------------------------------------------------------------------------
# Frozen set, budget and saved results (no API calls)
# ---------------------------------------------------------------------------

def frozen_sha256() -> str:
    """Fingerprint of the frozen eval set + answer key; saved with every answer."""
    digest = hashlib.sha256()
    for path in (EVALSET_PATH, ANSWER_KEY_PATH):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_eval_set() -> EvalSet:
    """Load the frozen eval set with ADK's own model (validates the format)."""
    return EvalSet.model_validate_json(EVALSET_PATH.read_text(encoding="utf-8"))


def expected_requests(eval_set: EvalSet) -> dict[str, int]:
    """Requests the run makes if the agent calls exactly the expected tools.

    Model requests per question = one per expected tool call (the model asks for the tool)
    + one for the final answer. Unanswerable questions have no expected tools; they are
    counted as one lookup + one answer (2). Embedding requests = one per expected
    search_documents call.
    """
    model = embeddings = 0
    for case in eval_set.eval_cases:
        tool_calls = case.conversation[0].intermediate_data.tool_uses
        model += (len(tool_calls) + 1) if tool_calls else 2
        embeddings += sum(1 for call in tool_calls if call.name == "search_documents")
    return {"model": model, "embeddings": embeddings}


def result_path(run_dir: Path, case_id: str) -> Path:
    """Where the saved answer of one question lives."""
    return run_dir / f"{case_id}.json"


def saved_case_ids(run_dir: Path, sha: str) -> set[str]:
    """Ids of questions already saved for this run; stop if any belongs to another set."""
    done = set()
    for path in run_dir.glob("*.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("frozen_sha256") != sha:
            sys.exit(f"{path.name} was produced with a different eval set. The set is "
                     "frozen: do not mix runs; use a new run name.")
        done.add(saved["case_id"])
    return done


def write_json_atomic(path: Path, data: dict) -> None:
    """Write a file in one step (temp file + rename), so an interrupt cannot half-write it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def log_attempt(run_dir: Path, record: dict) -> None:
    """Append one attempt (saved or not) to attempts.jsonl."""
    with open(run_dir / "attempts.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def classify(kind: str) -> str:
    """'not_run' for infrastructure failures (429, 503, database down), else 'answered'."""
    return "not_run" if kind in NOT_RUN_KINDS else "answered"


# ---------------------------------------------------------------------------
# Running one question (calls Gemini)
# ---------------------------------------------------------------------------

class EmbeddingCounter:
    """Counts embedding requests by wrapping db.embed_text (the tools call it through `db`)."""

    def __init__(self) -> None:
        from procurement_agent import db
        self.count = 0
        self._db = db
        self._original = db.embed_text

        def counting_embed_text(*args: Any, **kwargs: Any) -> Any:
            self.count += 1  # counted before the call: a failed request still counts
            return self._original(*args, **kwargs)

        db.embed_text = counting_embed_text


async def run_question(runner: InMemoryRunner,
                       question: str) -> tuple[list[Event], Optional[str], Optional[str]]:
    """Ask one question in a fresh session.

    Returns (events, limit_error, crash_error). `limit_error` is set when ADK stopped the
    question at the per-question limit: the agent looped, so it counts as a wrong answer.
    `crash_error` is set for any other exception (network, unexpected API error): that is
    treated as "not run", because it says nothing about the agent's answer.
    """
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    message = types.Content(role="user", parts=[types.Part(text=question)])
    events: list[Event] = []
    try:
        async for event in runner.run_async(
                user_id=USER_ID, session_id=session.id, new_message=message,
                run_config=RunConfig(max_llm_calls=MAX_MODEL_CALLS_PER_QUESTION)):
            events.append(event)
    except LlmCallsLimitExceededError:
        return events, f"stopped by ADK after {MAX_MODEL_CALLS_PER_QUESTION} model requests", None
    except Exception as exc:  # noqa: BLE001 - reported, never scored as wrong
        return events, None, f"{type(exc).__name__}: {exc}"
    return events, None, None


def to_invocation_json(events: list[Event], question: str) -> Optional[dict]:
    """Convert the events into an ADK Invocation (what TrajectoryEvaluator scores).

    ADK's own converter needs the user's message as the first event, as ADK's eval runner
    adds it; the runner itself does not emit it.
    """
    if not events:
        return None
    user_event = Event(author="user", invocation_id=events[0].invocation_id,
                       content=types.Content(role="user", parts=[types.Part(text=question)]))
    invocations = EvaluationGenerator.convert_events_to_eval_invocations([user_event, *events])
    return invocations[0].model_dump(mode="json", by_alias=True, exclude_none=True)


async def run(run_name: str, cap: int) -> None:
    """Run (or resume) every unsaved question of the frozen set."""
    from procurement_agent.agent import request_stats, root_agent
    from procurement_agent.chat import build_turn

    eval_set, sha = load_eval_set(), frozen_sha256()
    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    done = saved_case_ids(run_dir, sha)
    todo = [c for c in eval_set.eval_cases if c.eval_id not in done]
    print(f"{run_name}: {len(done)} saved, {len(todo)} to run. Cap: {cap} model requests "
          f"in this process, {MAX_MODEL_CALLS_PER_QUESTION} per question.")

    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    embeddings = EmbeddingCounter()
    for number, case in enumerate(todo, start=1):
        before = request_stats()
        if before["requests"] + MAX_MODEL_CALLS_PER_QUESTION > cap:
            print(f"Stopped before {case.eval_id}: it could pass the cap of {cap}. "
                  "Re-run later to resume.")
            break
        if embeddings.count >= MAX_EMBEDDINGS_PER_RUN:
            print(f"Stopped: {embeddings.count} embedding requests used. Re-run later.")
            break

        question = case.conversation[0].user_content.parts[0].text
        embed_before = embeddings.count
        started = time.monotonic()
        events, error, crash = await run_question(runner, question)
        wall = time.monotonic() - started
        after = request_stats()
        turn = build_turn(events)
        model_requests = after["requests"] - before["requests"]
        waited = after["throttle_wait_seconds"] - before["throttle_wait_seconds"]
        if crash:
            outcome = "not_run"
        elif error:
            outcome = "answered"
        else:
            outcome = classify(turn.kind)

        record = {
            "case_id": case.eval_id, "run": run_name, "outcome": outcome,
            "kind": "exception" if crash else turn.kind, "error": error or crash,
            "model_requests": model_requests,
            "embedding_requests": embeddings.count - embed_before,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        log_attempt(run_dir, record)
        status = f"[{number}/{len(todo)}] {case.eval_id}: {outcome} ({record['kind']}), " \
                 f"{model_requests} model + {record['embedding_requests']} embedding requests"
        if record["error"]:
            status += f" [{record['error'][:200]}]"
        if outcome == "not_run":
            print(status + " -> NOT saved. Stopping; run the same command later to resume.")
            break

        write_json_atomic(result_path(run_dir, case.eval_id), {
            **record,
            "frozen_sha256": sha,
            "gemini_model": os.environ.get("GEMINI_MODEL"),
            "question": question,
            "answer": turn.answer,
            "sources_line": turn.sources,
            "tool_calls": [{"name": c.name, "args": c.args, "result": c.result}
                           for c in turn.tool_calls],
            "wall_seconds": round(wall, 2),
            "throttle_wait_seconds": round(waited, 2),
            # Response time with the deliberate free-tier waits subtracted (see score.py).
            "answer_seconds": round(max(wall - waited, 0.0), 2),
            "invocation": to_invocation_json(events, question),
        })
        print(status + f", {wall:.1f} s ({wall - waited:.1f} s without waits)")

    totals = request_stats()
    print(f"This process: {totals['requests']} model requests, {embeddings.count} embedding "
          f"requests, {totals['throttle_wait_seconds']} s of throttle waits.")


def dry_run(run_name: str, cap: int) -> None:
    """Print what a run would do and its request budget. Makes no API calls."""
    eval_set, sha = load_eval_set(), frozen_sha256()
    run_dir = RESULTS_DIR / run_name
    done = saved_case_ids(run_dir, sha) if run_dir.exists() else set()
    todo = [c for c in eval_set.eval_cases if c.eval_id not in done]
    budget = expected_requests(EvalSet(eval_set_id=eval_set.eval_set_id, eval_cases=todo))
    print(f"Frozen set sha256: {sha[:16]}...  Run '{run_name}': {len(done)} saved, "
          f"{len(todo)} to run.")
    print(f"Expected if the agent follows the expected tools: {budget['model']} model + "
          f"{budget['embeddings']} embedding requests.")
    print(f"Hard limits: {MAX_MODEL_CALLS_PER_QUESTION} model requests per question, {cap} "
          f"per run (this process); new questions stop after {MAX_EMBEDDINGS_PER_RUN} "
          "embedding requests.")


def main() -> None:
    """Parse arguments and run (or dry-run) the evaluation."""
    parser = argparse.ArgumentParser(description="Run the frozen evaluation set once.")
    parser.add_argument("run_name", help="name of the run folder, for example run1")
    parser.add_argument("--cap", type=int, default=DEFAULT_RUN_CAP,
                        help=f"max model requests for this process (default {DEFAULT_RUN_CAP})")
    parser.add_argument("--dry-run", action="store_true", help="show the budget, call nothing")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args.run_name, args.cap)
        return
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(run(args.run_name, args.cap))


if __name__ == "__main__":
    main()
