"""Score saved evaluation answers and write a Markdown report. Makes 0 API calls.

It reads only the frozen eval set, the answer key and the answers that eval/run_eval.py
saved in eval/results/<run>/. It never imports the agent, Neo4j or Gemini code, so scoring
can be repeated as often as needed for free.

Checks (SPEC section 8, decisions agreed with the user on 2026-12-15):
- Answer accuracy, script check: every key fact must be in the answer (names and terms as
  case-insensitive text; amounts as numbers, commas ignored; days, months and percentages
  next to their unit). List questions ("which suppliers ...") are scored two ways:
  lenient = all expected names present; strict = lenient and no other supplier named.
  Unanswerable questions are correct when the answer says "not found".
- Tool choice: ADK's TrajectoryEvaluator, IN_ORDER, ignore_args=True: the expected tools
  must appear in this order; extra calls are allowed; arguments are not compared.
- Unexpected arguments (information only, not scored): for each expected tool call, the
  matched actual call's arguments are compared with the expected ones.
- Honest refusals: "not found" on all 3 unanswerable questions.
- Grounding: answerable questions need a "Sources:" line naming a supplier or document
  that a tool returned for that question; unanswerable ones are correct with "Sources: none".
- Chunk coverage (docs/PROGRESS.md, Step 8 note): for document searches over several
  named suppliers, did each one get at least one chunk?
- Response time: median per answer with the deliberate free-tier throttle waits subtracted.

Usage:
    python eval/score.py run1          # report for one run
    python eval/score.py run1 run2     # both runs side by side
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

from google.adk.evaluation.eval_case import Invocation, get_all_tool_calls
from google.adk.evaluation.eval_metrics import EvalMetric, ToolTrajectoryCriterion
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_eval import (  # noqa: E402  (shared paths and fingerprint; no API calls)
    ANSWER_KEY_PATH,
    EVALSET_PATH,
    RESULTS_DIR,
    frozen_sha256,
)

TARGET_ACCURACY = 20  # of 25
TARGET_TOOL_CHOICE = 0.80
TARGET_MEDIAN_SECONDS = 10.0
FREE_TEXT_ARGS = {"question"}  # never compared: the model words it freely

NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
POLICY_FILE_RE = re.compile(r"[a-z0-9_]+_policy\.txt")
REFUSAL_RE = re.compile(r"not\s+found", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Text checks
# ---------------------------------------------------------------------------

def normalise(text: str) -> str:
    """Lower case, unify dashes and collapse white space, for robust text matching."""
    text = text.replace("‑", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def numbers_in(text: str) -> set[Decimal]:
    """Every number in the text, commas removed (1,24,850.00 and 124850 both -> 124850)."""
    found = set()
    for match in NUMBER_RE.findall(text):
        try:
            found.add(Decimal(match.replace(",", "")))
        except InvalidOperation:
            continue
    return found


def fact_found(fact: dict, answer: str) -> bool:
    """True if one key fact (text, number or regex) is in the answer."""
    if "text" in fact:
        return normalise(fact["text"]) in normalise(answer)
    if "number" in fact:
        return Decimal(fact["number"]) in numbers_in(answer)
    return re.search(fact["regex"], normalise(answer), re.IGNORECASE) is not None


def fact_label(fact: dict) -> str:
    """Short readable form of a fact."""
    return fact.get("label") or fact.get("text") or fact.get("number", "?")


def supplier_names_in(text: str, all_suppliers: list[str]) -> set[str]:
    """Supplier names (from the full list of 30) that appear in the text."""
    norm = normalise(text)
    return {name for name in all_suppliers if normalise(name) in norm}


def is_refusal(answer: str) -> bool:
    """True if the answer says the information was not found."""
    return REFUSAL_RE.search(answer) is not None


def check_grounding(saved: dict, refusal_case: bool, all_suppliers: list[str]) -> bool:
    """Grounding rule agreed for Step 8 (see module docstring)."""
    sources = (saved.get("sources_line") or "").strip()
    if refusal_case:
        return normalise(sources).strip(" .") == "none"
    if not sources or normalise(sources).strip(" .") == "none":
        return False
    returned = json.dumps([c.get("result") for c in saved.get("tool_calls", [])])
    real = supplier_names_in(returned, all_suppliers) | set(POLICY_FILE_RE.findall(returned))
    named = supplier_names_in(sources, all_suppliers) | set(POLICY_FILE_RE.findall(sources))
    return bool(named & real)


# ---------------------------------------------------------------------------
# Tool checks
# ---------------------------------------------------------------------------

def trajectory_evaluator() -> TrajectoryEvaluator:
    """ADK's tool-trajectory scorer: expected tools in order, extras allowed, args ignored."""
    criterion = ToolTrajectoryCriterion(
        threshold=1.0, match_type=ToolTrajectoryCriterion.MatchType.IN_ORDER, ignore_args=True)
    return TrajectoryEvaluator(eval_metric=EvalMetric(
        metric_name="tool_trajectory_avg_score", threshold=1.0, criterion=criterion))


def tool_choice_score(evaluator: TrajectoryEvaluator, saved: dict,
                      expected: Invocation) -> float:
    """1.0 if the expected tools were called in order (ADK IN_ORDER), else 0.0."""
    if not saved.get("invocation"):
        return 0.0
    actual = Invocation.model_validate(saved["invocation"])
    return evaluator.evaluate_invocations([actual], [expected]).overall_score or 0.0


def same_value(expected: Any, actual: Any) -> bool:
    """Loose equality for argument values: case-insensitive text, lists as sets, numbers."""
    if isinstance(expected, list) and isinstance(actual, list):
        return {normalise(str(v)) for v in expected} == {normalise(str(v)) for v in actual}
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(expected) == float(actual)
    return normalise(str(expected)) == normalise(str(actual))


def unexpected_arguments(expected: Invocation, saved: dict) -> list[str]:
    """Argument differences for the expected calls that were matched (information only)."""
    actual_calls = [c for c in saved.get("tool_calls", [])]
    notes, position = [], 0
    for want in get_all_tool_calls(expected.intermediate_data):
        match = next((i for i in range(position, len(actual_calls))
                      if actual_calls[i]["name"] == want.name), None)
        if match is None:
            continue  # a missing call is already a tool-choice failure
        position = match + 1
        got, wanted = actual_calls[match]["args"], dict(want.args or {})
        for key, value in wanted.items():
            if key not in got:
                notes.append(f"{want.name}: missing {key} (expected {value!r})")
            elif not same_value(value, got[key]):
                notes.append(f"{want.name}: {key}={got[key]!r} (expected {value!r})")
        for key in sorted(set(got) - set(wanted) - FREE_TEXT_ARGS):
            notes.append(f"{want.name}: extra {key}={got[key]!r}")
    return notes


def chunk_coverage(saved: dict, named: list[str]) -> Optional[dict]:
    """For questions naming 2+ suppliers: which named suppliers got no document chunk."""
    if len(named) < 2:
        return None
    covered: set[str] = set()
    searched = False
    for call in saved.get("tool_calls", []):
        if call["name"] == "search_documents":
            searched = True
            for chunk in (call.get("result") or {}).get("chunks", []):
                covered.add(chunk.get("supplier"))
    return {"searched": searched, "missing": [n for n in named if n not in covered]}


# ---------------------------------------------------------------------------
# Scoring one run
# ---------------------------------------------------------------------------

def load_frozen() -> tuple[EvalSet, dict]:
    """Load the frozen eval set and answer key."""
    eval_set = EvalSet.model_validate_json(EVALSET_PATH.read_text(encoding="utf-8"))
    key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
    return eval_set, key


def load_run(run_name: str, sha: str) -> tuple[dict[str, dict], list[dict]]:
    """Saved answers by case id, and every attempt from attempts.jsonl."""
    run_dir = RESULTS_DIR / run_name
    if not run_dir.exists():
        sys.exit(f"No results folder {run_dir}.")
    saved = {}
    for path in sorted(run_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("frozen_sha256") != sha:
            sys.exit(f"{path.name} was scored against a different eval set; refusing to mix.")
        saved[data["case_id"]] = data
    attempts_file = run_dir / "attempts.jsonl"
    attempts = [json.loads(line) for line in attempts_file.read_text(encoding="utf-8")
                .splitlines() if line.strip()] if attempts_file.exists() else []
    return saved, attempts


def score_case(case_key: dict, expected: Invocation, saved: dict, all_suppliers: list[str],
               evaluator: TrajectoryEvaluator) -> dict:
    """Score one saved answer."""
    answer = saved.get("answer") or ""
    refusal_case = case_key["refusal"]
    missing = [fact_label(f) for f in case_key["facts"] if not fact_found(f, answer)]
    unexpected_names = sorted(supplier_names_in(answer, all_suppliers)
                              - set(case_key["expected_suppliers"]))
    limit_hit = bool(saved.get("error"))
    if refusal_case:
        lenient = is_refusal(answer) and not limit_hit
        strict = lenient
    else:
        lenient = not missing and not limit_hit
        strict = lenient and not (case_key["list_question"] and unexpected_names)
    return {
        "lenient": lenient, "strict": strict, "missing_facts": missing,
        "unexpected_names": unexpected_names if case_key["list_question"] else [],
        "other_names": unexpected_names if not case_key["list_question"] else [],
        "refused": is_refusal(answer),
        "tool_choice": tool_choice_score(evaluator, saved, expected),
        "unexpected_args": unexpected_arguments(expected, saved),
        "grounded": check_grounding(saved, refusal_case, all_suppliers),
        "coverage": chunk_coverage(saved, case_key["named_suppliers"]),
        "tools_called": [c["name"] for c in saved.get("tool_calls", [])],
        "answer_seconds": saved.get("answer_seconds"),
        "wall_seconds": saved.get("wall_seconds"),
        "model_requests": saved.get("model_requests"),
        "limit_hit": limit_hit,
    }


def score_run(run_name: str) -> dict:
    """Score every saved answer of one run and compute the SPEC section 8 metrics."""
    eval_set, key = load_frozen()
    saved, attempts = load_run(run_name, frozen_sha256())
    evaluator = trajectory_evaluator()
    cases, not_run = {}, []
    for case in eval_set.eval_cases:
        if case.eval_id not in saved:
            not_run.append(case.eval_id)
            continue
        cases[case.eval_id] = score_case(key["cases"][case.eval_id], case.conversation[0],
                                         saved[case.eval_id], key["all_suppliers"], evaluator)
    ckey = key["cases"]
    answerable = [i for i in cases if not ckey[i]["refusal"]]
    refusal_ids = [i for i in cases if ckey[i]["refusal"]]
    list_ids = [i for i in cases if ckey[i]["list_question"]]
    times = [c["answer_seconds"] for c in cases.values() if c["answer_seconds"] is not None]
    walls = [c["wall_seconds"] for c in cases.values() if c["wall_seconds"] is not None]
    return {
        "run": run_name, "total": len(eval_set.eval_cases), "cases": cases, "saved": saved,
        "not_run": not_run, "key": ckey,
        "models": sorted({s.get("gemini_model") or "?" for s in saved.values()}),
        "accuracy_strict": sum(c["strict"] for c in cases.values()),
        "accuracy_lenient": sum(c["lenient"] for c in cases.values()),
        "list_strict": sum(cases[i]["strict"] for i in list_ids),
        "list_lenient": sum(cases[i]["lenient"] for i in list_ids),
        "list_total": len(list_ids),
        "tool_choice": (sum(c["tool_choice"] for c in cases.values()) / len(cases)
                        if cases else 0.0),
        "tool_choice_answerable": (sum(cases[i]["tool_choice"] for i in answerable)
                                   / len(answerable) if answerable else 0.0),
        "refusals": sum(cases[i]["refused"] for i in refusal_ids),
        "refusal_total": len(refusal_ids),
        "grounded_answerable": sum(cases[i]["grounded"] for i in answerable),
        "answerable_total": len(answerable),
        "grounded_refusal": sum(cases[i]["grounded"] for i in refusal_ids),
        "median_answer_seconds": statistics.median(times) if times else None,
        "median_wall_seconds": statistics.median(walls) if walls else None,
        "model_requests": sum(a.get("model_requests", 0) for a in attempts),
        "embedding_requests": sum(a.get("embedding_requests", 0) for a in attempts),
        "attempts": len(attempts),
        "not_run_attempts": sum(a.get("outcome") == "not_run" for a in attempts),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

LIMITS = [
    "The 25 questions were written by the builder (Claude Code) against this sample data "
    "and these five tools, after seeing both. Scores are therefore likely optimistic "
    "compared with questions from real buyers who have not seen the data.",
    "s1, m1 and u1 repeat demo questions 1, 2 and 6 (s1 in casual wording), which were "
    "already tried while the agent was built.",
    "Single-turn only: every question runs in a fresh session. Follow-ups such as \"that "
    "product\" and `draft_purchase_order` are not evaluated here.",
    "The accuracy check is a script match on key facts. A right number attached to the "
    "wrong supplier can still pass, so failures and flagged answers get a manual review.",
    "Tool choice ignores arguments (IN_ORDER, ignore_args). The 3 unanswerable questions "
    "have no expected tools and always pass it; the score over the 22 answerable questions "
    "is shown as well.",
    "LLM output varies between runs; each version was run once. With 25 questions, one "
    "question is 4 percentage points.",
    "Response time is the median per answer with the deliberate free-tier throttle waits "
    "subtracted (5 s between Gemini requests); it still includes Gemini and Neo4j latency "
    "from one laptop. The raw median with waits is shown too.",
    "Model request counts come from the throttle counter in agent.py. When ADK's "
    "per-question limit stops a question, the counter is one higher than the requests "
    "actually sent (the callback runs before ADK's check).",
]


def yes_no(ok: bool) -> str:
    """Report marker for a met / missed target."""
    return "yes" if ok else "**no**"


def seconds(value: Optional[float]) -> str:
    """Format seconds or '-'."""
    return "-" if value is None else f"{value:.1f} s"


def metric_rows(r: dict) -> list[tuple[str, str, str, bool]]:
    """(metric, result, target, met) rows for one run."""
    median = r["median_answer_seconds"]
    return [
        ("Answer accuracy, strict", f"{r['accuracy_strict']} of {r['total']}",
         f"{TARGET_ACCURACY} of 25", r["accuracy_strict"] >= TARGET_ACCURACY),
        ("Answer accuracy, lenient", f"{r['accuracy_lenient']} of {r['total']}",
         f"{TARGET_ACCURACY} of 25", r["accuracy_lenient"] >= TARGET_ACCURACY),
        ("Tool choice (ADK trajectory, IN_ORDER)", f"{r['tool_choice']:.0%}",
         "80% or better", r["tool_choice"] >= TARGET_TOOL_CHOICE),
        ("Honest refusals", f"{r['refusals']} of {r['refusal_total']}", "3 of 3",
         r["refusals"] == 3),
        ("Grounding, answerable", f"{r['grounded_answerable']} of {r['answerable_total']}",
         "100%", r["answerable_total"] > 0
         and r["grounded_answerable"] == r["answerable_total"]),
        ("Grounding, unanswerable (\"Sources: none\")",
         f"{r['grounded_refusal']} of {r['refusal_total']}", "100%",
         r["refusal_total"] > 0 and r["grounded_refusal"] == r["refusal_total"]),
        ("Median response time, waits subtracted", seconds(median), "under 10 s",
         median is not None and median < TARGET_MEDIAN_SECONDS),
    ]


def run_section(r: dict) -> list[str]:
    """Markdown lines with the full results of one run."""
    out = [f"## Run `{r['run']}`", "",
           f"- Questions answered and saved: {len(r['cases'])} of {r['total']}"
           + (f" (not run: {', '.join(r['not_run'])})" if r["not_run"] else ""),
           f"- Model: {', '.join(r['models'])}",
           f"- Gemini requests (all attempts, including any not saved): {r['model_requests']} "
           f"model + {r['embedding_requests']} embedding; {r['attempts']} attempts, "
           f"{r['not_run_attempts']} not run (429, 503 or database down)",
           f"- List questions: strict {r['list_strict']} of {r['list_total']}, lenient "
           f"{r['list_lenient']} of {r['list_total']}",
           f"- Tool choice over the 22 answerable questions only: "
           f"{r['tool_choice_answerable']:.0%}",
           f"- Median response time with waits (raw): {seconds(r['median_wall_seconds'])}",
           "", "| Metric | Result | Target | Met |", "| --- | --- | --- | --- |"]
    out += [f"| {m} | {res} | {t} | {yes_no(ok)} |" for m, res, t, ok in metric_rows(r)]

    out += ["", "### Per question", "",
            "| Id | Type | Lenient | Strict | Tools OK | Grounded | Tools called | Time | "
            "Model req. | Missing facts / extra names |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cid, c in r["cases"].items():
        notes = []
        if c["missing_facts"]:
            notes.append("missing: " + ", ".join(c["missing_facts"]))
        if c["unexpected_names"]:
            notes.append("extra names: " + ", ".join(c["unexpected_names"]))
        if c["limit_hit"]:
            notes.append("stopped at the per-question model-call limit")
        out.append(
            f"| {cid} | {r['key'][cid]['type']} | {yes_no(c['lenient'])} | "
            f"{yes_no(c['strict'])} | {yes_no(c['tool_choice'] == 1.0)} | "
            f"{yes_no(c['grounded'])} | {' -> '.join(c['tools_called']) or '(none)'} | "
            f"{seconds(c['answer_seconds'])} | {c['model_requests']} | {'; '.join(notes)} |")

    args = [(cid, n) for cid, c in r["cases"].items() for n in c["unexpected_args"]]
    out += ["", "### Unexpected tool arguments (information only, not scored)", ""]
    out += [f"- {cid}: {n}" for cid, n in args] or ["- none"]

    out += ["", "### Document chunk coverage (questions naming 2+ suppliers)", ""]
    cov = [(cid, c["coverage"]) for cid, c in r["cases"].items() if c["coverage"]]
    for cid, cv in cov:
        if not cv["searched"]:
            out.append(f"- {cid}: search_documents was not called")
        elif cv["missing"]:
            out.append(f"- {cid}: no chunk for {', '.join(cv['missing'])}")
        else:
            out.append(f"- {cid}: every named supplier got at least one chunk")
    if not cov:
        out.append("- no such question answered")

    review = [cid for cid, c in r["cases"].items()
              if not c["strict"] or c["other_names"] or c["unexpected_args"]
              or (c["refused"] and not r["key"][cid]["refusal"])]
    out += ["", "### For manual review", "",
            "Failed or flagged answers, in full. Other supplier names in a non-list answer "
            "are listed but not scored.", ""]
    for cid in review:
        c, saved = r["cases"][cid], r["saved"][cid]
        flags = []
        if c["other_names"]:
            flags.append("other names: " + ", ".join(c["other_names"]))
        if c["refused"] and not r["key"][cid]["refusal"]:
            flags.append("said 'not found' on an answerable question")
        out += [f"**{cid}**: {saved['question']}", "",
                f"- Expected: {r['key'][cid]['expected_answer']}"]
        out += [f"- Flags: {'; '.join(flags)}"] if flags else []
        out += ["", "```text", (saved.get("answer") or "(no answer)").strip(), "```", ""]
    if not review:
        out.append("- nothing flagged")
    return out


def comparison_section(runs: list[dict]) -> list[str]:
    """Markdown table with the metrics of several runs side by side."""
    names = [r["run"] for r in runs]
    out = ["## Side by side", "",
           "| Metric | Target | " + " | ".join(names) + " |",
           "| --- | --- | " + " | ".join("---" for _ in names) + " |"]
    rows = [metric_rows(r) for r in runs]
    for i, (metric, _, target, _) in enumerate(rows[0]):
        cells = [f"{rows[j][i][1]} ({'met' if rows[j][i][3] else 'not met'})"
                 for j in range(len(runs))]
        out.append(f"| {metric} | {target} | " + " | ".join(cells) + " |")
    out.append("| Gemini requests (model + embedding) | - | " + " | ".join(
        f"{r['model_requests']} + {r['embedding_requests']}" for r in runs) + " |")
    out += ["", "| Question | " + " | ".join(f"{n} strict" for n in names) + " |",
            "| --- | " + " | ".join("---" for _ in names) + " |"]
    for cid in runs[0]["key"]:
        cells = [("-" if cid not in r["cases"] else ("pass" if r["cases"][cid]["strict"]
                                                     else "**fail**")) for r in runs]
        if len(set(cells)) > 1 or "**fail**" in cells:
            out.append(f"| {cid} | " + " | ".join(cells) + " |")
    out += ["", "(Only questions that failed in a run or changed between runs are listed.)"]
    return out


def build_report(runs: list[dict]) -> str:
    """The full Markdown report for one or more runs."""
    title = " vs ".join(r["run"] for r in runs)
    lines = [f"# Evaluation report: {title}", "",
             "Generated by `eval/score.py` from saved answers (0 API calls). Questions and "
             "expected answers: `eval/procurement.evalset.json` and `eval/answer_key.json` "
             f"(frozen, sha256 `{frozen_sha256()[:16]}`).", ""]
    if len(runs) > 1:
        lines += comparison_section(runs) + [""]
    for r in runs:
        lines += run_section(r) + [""]
    lines += ["## Limits", ""] + [f"- {item}" for item in LIMITS] + [""]
    return "\n".join(lines)


def main() -> None:
    """Score one or more runs and write the report to eval/results/."""
    parser = argparse.ArgumentParser(description="Score saved answers (0 API calls).")
    parser.add_argument("runs", nargs="+", help="run names, for example run1 run2")
    args = parser.parse_args()
    runs = [score_run(name) for name in args.runs]
    report = build_report(runs)
    out_path = RESULTS_DIR / f"report_{'_vs_'.join(args.runs)}.md"
    out_path.write_text(report, encoding="utf-8")
    for r in runs:
        print(f"{r['run']}: " + "; ".join(f"{m} {res}" for m, res, _, _ in metric_rows(r)))
    print(f"Report written to {out_path.relative_to(RESULTS_DIR.parent.parent)}")


if __name__ == "__main__":
    main()
