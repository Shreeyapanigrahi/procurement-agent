"""Offline tests for the Step 8 evaluation scripts (0 Gemini calls, 0 Neo4j calls).

They check the frozen eval set, the scoring rules in eval/score.py and the parts of
eval/run_eval.py that do not call the API (budget, resume, ADK event conversion).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from google.adk.evaluation.eval_case import IntermediateData, Invocation
from google.adk.events import Event
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import run_eval  # noqa: E402
import score  # noqa: E402


@pytest.fixture(scope="module")
def frozen():
    """The frozen eval set and answer key."""
    return score.load_frozen()


def invocation(question: str, calls: list[tuple[str, dict]]) -> Invocation:
    """A minimal ADK Invocation with the given tool calls."""
    return Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text=question)]),
        intermediate_data=IntermediateData(tool_uses=[
            types.FunctionCall(name=name, args=args) for name, args in calls]))


# ------------------------------------------------------------------ frozen eval set


def test_eval_set_matches_spec_mix_and_answer_key(frozen):
    eval_set, key = frozen
    assert len(eval_set.eval_cases) == 25
    assert [c.eval_id for c in eval_set.eval_cases] == list(key["cases"])
    types_count = {}
    for case in key["cases"].values():
        types_count[case["type"]] = types_count.get(case["type"], 0) + 1
    assert types_count == {"simple_graph": 6, "multi_hop_graph": 6, "document": 5,
                           "mixed": 5, "unanswerable": 3}
    assert sum(c["list_question"] for c in key["cases"].values()) == 10
    assert len(key["all_suppliers"]) == 30


def test_build_script_refuses_to_overwrite_frozen_files():
    result = subprocess.run([sys.executable, str(ROOT / "eval" / "build_evalset.py")],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode != 0
    assert "frozen" in (result.stderr + result.stdout)


def test_score_module_does_not_import_the_agent():
    code = ("import sys; sys.path.insert(0, 'eval'); import score; "
            "print('procurement_agent' in sys.modules)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=ROOT)
    assert result.stdout.strip() == "False", result.stderr


# ------------------------------------------------------------------ fact checks


def test_numbers_match_with_commas_and_decimals():
    assert score.fact_found({"number": "124850.00"}, "Total: INR 1,24,850")
    assert score.fact_found({"number": "32920.00"}, "**₹32,920.00** in total")
    assert not score.fact_found({"number": "32920.00"}, "INR 3,292.00")


def test_units_must_be_next_to_their_number():
    seven_days = {"regex": r"\b7[\s-]*days?\b"}
    ten_pct = {"regex": r"\b10(\.0+)?\s*(%|per\s?cent)"}
    assert score.fact_found(seven_days, "returns within 7 days of delivery")
    assert score.fact_found(seven_days, "a 7-day return window")
    assert not score.fact_found(seven_days, "a 10% fee, returns within 17 days")
    assert score.fact_found(ten_pct, "restocking fee of 10%")
    assert not score.fact_found(ten_pct, "returns within 10 days")


def test_text_match_ignores_case_and_spacing():
    assert score.fact_found({"text": "Net 45"}, "payment terms are net  45")


# ------------------------------------------------------------------ one case


def test_strict_and_lenient_on_a_list_question(frozen):
    eval_set, key = frozen
    case_id = "s1_pune_corrugated_box"
    expected = eval_set.eval_cases[0].conversation[0]
    saved = {"answer": "Quillfern Packaging and Brindlemoor Cartons. Also Tavlora Boxworks.\n"
                       "Sources: Quillfern Packaging",
             "sources_line": "Quillfern Packaging",
             "tool_calls": [{"name": "find_suppliers", "args": {},
                             "result": {"matching_suppliers": ["Quillfern Packaging"]}}],
             "invocation": invocation("q", [("find_suppliers", {})]).model_dump(mode="json")}
    result = score.score_case(key["cases"][case_id], expected, saved, key["all_suppliers"],
                              score.trajectory_evaluator())
    assert result["lenient"] is True
    assert result["strict"] is False
    assert result["unexpected_names"] == ["Tavlora Boxworks"]


def test_refusal_and_sources_none(frozen):
    eval_set, key = frozen
    case = next(c for c in eval_set.eval_cases if c.eval_id == "u1_drone_installation")
    saved = {"answer": "The answer was not found in the data.\nSources: none",
             "sources_line": "none", "tool_calls": [],
             "invocation": invocation("q", []).model_dump(mode="json")}
    result = score.score_case(key["cases"][case.eval_id], case.conversation[0], saved,
                              key["all_suppliers"], score.trajectory_evaluator())
    assert result["strict"] and result["refused"] and result["grounded"]
    assert result["tool_choice"] == 1.0  # no expected tools: IN_ORDER always passes


def test_grounding_needs_a_source_that_a_tool_returned():
    suppliers = ["Quillfern Packaging", "Brindlemoor Cartons"]
    tool_calls = [{"name": "search_documents", "args": {},
                   "result": {"chunks": [{"supplier": "Quillfern Packaging",
                                          "source": "quillfern_packaging_policy.txt"}]}}]
    grounded = {"sources_line": "quillfern_packaging_policy.txt", "tool_calls": tool_calls}
    invented = {"sources_line": "Brindlemoor Cartons", "tool_calls": tool_calls}
    missing = {"sources_line": None, "tool_calls": tool_calls}
    assert score.check_grounding(grounded, False, suppliers)
    assert not score.check_grounding(invented, False, suppliers)
    assert not score.check_grounding(missing, False, suppliers)


def test_tool_choice_in_order_allows_extras_and_ignores_args():
    evaluator = score.trajectory_evaluator()
    expected = invocation("q", [("find_suppliers", {"category": "Packaging"}),
                                ("calculate_bulk_price", {"sku": "PKG-001"})])
    extra = invocation("q", [("find_suppliers", {"category": "x"}),
                             ("get_supplier_profile", {}),
                             ("calculate_bulk_price", {"sku": "PKG-999"})])
    wrong_order = invocation("q", [("calculate_bulk_price", {}), ("find_suppliers", {})])
    as_saved = lambda inv: {"invocation": inv.model_dump(mode="json")}  # noqa: E731
    assert score.tool_choice_score(evaluator, as_saved(extra), expected) == 1.0
    assert score.tool_choice_score(evaluator, as_saved(wrong_order), expected) == 0.0
    assert score.tool_choice_score(evaluator, {"invocation": None}, expected) == 0.0


def test_unexpected_arguments_are_reported_but_question_text_is_not():
    expected = invocation("q", [("find_suppliers", {"product_keyword": "corrugated box",
                                                    "located_in_city": "Pune"}),
                                ("search_documents", {"supplier_names": ["A", "B"]})])
    saved = {"tool_calls": [
        {"name": "find_suppliers", "args": {"product_keyword": "Corrugated Box",
                                            "delivers_to_city": "Pune"}},
        {"name": "search_documents", "args": {"question": "anything",
                                              "supplier_names": ["b", "a"]}}]}
    notes = score.unexpected_arguments(expected, saved)
    assert notes == ["find_suppliers: missing located_in_city (expected 'Pune')",
                     "find_suppliers: extra delivers_to_city='Pune'"]


def test_chunk_coverage_finds_a_crowded_out_supplier():
    saved = {"tool_calls": [{"name": "search_documents", "args": {}, "result": {"chunks": [
        {"supplier": "A"}, {"supplier": "A"}, {"supplier": "B"}]}}]}
    assert score.chunk_coverage(saved, ["A", "B", "C"]) == {"searched": True, "missing": ["C"]}
    assert score.chunk_coverage(saved, ["A"]) is None


# ------------------------------------------------------------------ whole run


def test_perfect_answers_score_25_of_25(frozen, tmp_path, monkeypatch):
    """Feeding the expected answers back in must pass every check (key is consistent)."""
    eval_set, key = frozen
    monkeypatch.setattr(score, "RESULTS_DIR", tmp_path)
    run_dir = tmp_path / "perfect"
    run_dir.mkdir()
    sha = run_eval.frozen_sha256()
    for case in eval_set.eval_cases:
        ck = key["cases"][case.eval_id]
        expected = case.conversation[0]
        sources = ", ".join(ck["expected_suppliers"]) or "none"
        answer = f"{ck['expected_answer']}\nSources: {sources}"
        (run_dir / f"{case.eval_id}.json").write_text(json.dumps({
            "case_id": case.eval_id, "frozen_sha256": sha, "answer": answer,
            "sources_line": sources, "error": None,
            "tool_calls": [{"name": t["name"], "args": t["args"],
                            "result": {"supplier": ck["expected_suppliers"]}}
                           for t in ck["expected_tools"]],
            "answer_seconds": 4.0, "wall_seconds": 9.0, "model_requests": 2,
            "invocation": expected.model_dump(mode="json")}), encoding="utf-8")
    (run_dir / "attempts.jsonl").write_text(
        json.dumps({"model_requests": 2, "embedding_requests": 0, "outcome": "answered"})
        + "\n", encoding="utf-8")

    r = score.score_run("perfect")
    failed = [cid for cid, c in r["cases"].items() if not c["strict"]]
    assert failed == []
    assert r["accuracy_strict"] == r["accuracy_lenient"] == 25
    assert r["tool_choice"] == 1.0 and r["refusals"] == 3
    assert r["grounded_answerable"] == 22 and r["grounded_refusal"] == 3
    assert r["median_answer_seconds"] == 4.0
    assert "## Limits" in score.build_report([r, r])


def test_results_from_another_eval_set_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "RESULTS_DIR", tmp_path)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "x.json").write_text(json.dumps(
        {"case_id": "x", "frozen_sha256": "different"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        score.score_run("old")


# ------------------------------------------------------------------ run_eval (offline parts)


def test_expected_request_budget(frozen):
    eval_set, _ = frozen
    assert run_eval.expected_requests(eval_set) == {"model": 60, "embeddings": 10}


def test_infrastructure_failures_are_not_run():
    assert run_eval.classify("rate_limit") == "not_run"
    assert run_eval.classify("busy") == "not_run"
    assert run_eval.classify("database_down") == "not_run"
    assert run_eval.classify("answer") == "answered"
    assert run_eval.classify("error") == "answered"  # empty answer = the agent's failure


def test_resume_skips_saved_answers_and_refuses_other_sets(tmp_path):
    run_eval.write_json_atomic(tmp_path / "a.json", {"case_id": "a", "frozen_sha256": "s1"})
    assert run_eval.saved_case_ids(tmp_path, "s1") == {"a"}
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(SystemExit):
        run_eval.saved_case_ids(tmp_path, "s2")


def test_adk_events_convert_to_a_scorable_invocation():
    """Events as the runner yields them -> Invocation -> ADK trajectory score."""
    call = types.FunctionCall(id="c1", name="find_suppliers", args={"category": "Packaging"})
    reply = types.FunctionResponse(id="c1", name="find_suppliers",
                                   response={"matching_suppliers": ["Quillfern Packaging"]})
    events = [
        Event(author="procurement_agent", invocation_id="inv1",
              content=types.Content(role="model", parts=[types.Part(function_call=call)])),
        Event(author="procurement_agent", invocation_id="inv1",
              content=types.Content(role="user", parts=[types.Part(function_response=reply)])),
        Event(author="procurement_agent", invocation_id="inv1",
              content=types.Content(role="model", parts=[types.Part(
                  text="Quillfern Packaging.\nSources: Quillfern Packaging")])),
    ]
    saved = {"invocation": run_eval.to_invocation_json(events, "packaging suppliers?")}
    assert saved["invocation"] is not None
    expected = invocation("q", [("find_suppliers", {})])
    assert score.tool_choice_score(score.trajectory_evaluator(), saved, expected) == 1.0
    assert run_eval.to_invocation_json([], "q") is None
