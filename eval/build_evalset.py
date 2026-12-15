"""Build the frozen Step 8 evaluation set and its answer key from the sample data.

Reads only the CSV files in data/output/ (no Neo4j, no Gemini). Every expected answer is
computed here from the raw data, independently of the agent's tools, so a bug in a tool
cannot hide in the answer key.

Writes two files:
- eval/procurement.evalset.json: ADK EvalSet (question, reference answer, expected tools).
- eval/answer_key.json: the key facts each answer must contain, used by eval/score.py.

The set is frozen before run 1: the script refuses to overwrite existing files unless
--force is given, and run 2 must use the same 25 questions.

Usage:
    python eval/build_evalset.py          # write both files (fails if they exist)
    python eval/build_evalset.py --show   # only print the questions and answers
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Optional

from google.adk.evaluation.eval_case import EvalCase, IntermediateData, Invocation, SessionInput
from google.adk.evaluation.eval_set import EvalSet
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "output"
EVALSET_PATH = ROOT / "eval" / "procurement.evalset.json"
ANSWER_KEY_PATH = ROOT / "eval" / "answer_key.json"
APP_NAME = "procurement_agent"
FROZEN_ON = "2026-12-15"

# Question types and how many of each SPEC section 8 asks for.
TYPE_COUNTS = {
    "simple_graph": 6,
    "multi_hop_graph": 6,
    "document": 5,
    "mixed": 5,
    "unanswerable": 3,
}


# ---------------------------------------------------------------------------
# Loading the sample data
# ---------------------------------------------------------------------------

def read_csv(name: str) -> list[dict]:
    """Return the rows of one CSV file in data/output/ as dicts."""
    with open(DATA_DIR / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class Data:
    """The sample data in plain Python structures."""

    def __init__(self) -> None:
        self.suppliers = {row["name"]: row for row in read_csv("suppliers.csv")}
        self.products = read_csv("products.csv")
        self.products_by_sku = {row["sku"]: row for row in self.products}
        self.tiers: dict[str, list[tuple[int, Decimal]]] = {}
        for row in read_csv("price_tiers.csv"):
            self.tiers.setdefault(row["sku"], []).append(
                (int(row["minQty"]), Decimal(row["unitPrice"])))
        self.certs: dict[str, set[str]] = {}
        for row in read_csv("supplier_certifications.csv"):
            self.certs.setdefault(row["supplier"], set()).add(row["certification"])
        self.lead_days = {(row["supplier"], row["city"]): int(row["leadDays"])
                          for row in read_csv("supplier_delivery.csv")}
        self.policy = {row["supplier"]: row for row in read_csv("policy_facts.csv")}


def product_rows(data: Data, keyword: Optional[str] = None,
                 category: Optional[str] = None) -> list[dict]:
    """Products whose name contains `keyword` and/or whose category equals `category`."""
    rows = data.products
    if keyword:
        rows = [r for r in rows if keyword.lower() in r["name"].lower()]
    if category:
        rows = [r for r in rows if r["category"].lower() == category.lower()]
    return rows


def matching_rows(data: Data, rows: list[dict], located_in: Optional[str] = None,
                  delivers_to: Optional[str] = None, max_days: Optional[int] = None,
                  cert: Optional[str] = None,
                  max_price: Optional[Decimal] = None) -> list[dict]:
    """Keep product rows whose supplier meets every given condition."""
    kept = []
    for row in rows:
        supplier = row["supplier"]
        if located_in and data.suppliers[supplier]["city"] != located_in:
            continue
        if cert and cert not in data.certs.get(supplier, set()):
            continue
        if delivers_to:
            days = data.lead_days.get((supplier, delivers_to))
            if days is None or (max_days is not None and days > max_days):
                continue
        if max_price is not None and Decimal(row["unitPrice"]) >= max_price:
            continue
        kept.append(row)
    return kept


def supplier_names(rows: list[dict]) -> list[str]:
    """Distinct supplier names of the given product rows, sorted."""
    return sorted({row["supplier"] for row in rows})


def quote(data: Data, sku: str, quantity: int) -> dict:
    """Bulk price for `quantity` units of `sku`: tier = highest min qty not above quantity."""
    product = data.products_by_sku[sku]
    list_price = Decimal(product["unitPrice"])
    min_order = int(product["minOrderQty"])
    if quantity < min_order:
        return {"below_minimum": True, "min_order": min_order}
    tier_price = max((t for t in data.tiers[sku] if t[0] <= quantity), key=lambda t: t[0])[1]
    total = tier_price * quantity
    list_total = list_price * quantity
    return {"below_minimum": False, "unit_price": tier_price, "total": total,
            "list_total": list_total, "saving": list_total - total}


# ---------------------------------------------------------------------------
# Key facts: what a correct answer must contain
# ---------------------------------------------------------------------------

def text(value: str) -> dict:
    """Fact: this text must appear in the answer (case-insensitive)."""
    return {"text": value}


def number(value: Decimal | int | str) -> dict:
    """Fact: this number must appear in the answer (commas ignored, 18.7 == 18.70)."""
    return {"number": str(value)}


def days(n: int) -> dict:
    """Fact: 'n days' or 'n-day' must appear (the number next to its unit)."""
    return {"regex": rf"\b{n}[\s-]*days?\b", "label": f"{n} days"}


def months(n: int) -> dict:
    """Fact: 'n months' or 'n-month' must appear."""
    return {"regex": rf"\b{n}[\s-]*months?\b", "label": f"{n} months"}


def percent(n: int) -> dict:
    """Fact: 'n%' or 'n percent' must appear."""
    return {"regex": rf"\b{n}(\.0+)?\s*(%|per\s?cent)", "label": f"{n}%"}


def money(value: Decimal) -> str:
    """Format an INR amount for the readable expected answer, for example 74,800.00."""
    return f"{value:,.2f}"


def call(name: str, **args: Any) -> dict:
    """An expected tool call. Arguments are information only (scoring ignores them)."""
    return {"name": name, "args": args}


# ---------------------------------------------------------------------------
# The 25 questions
# ---------------------------------------------------------------------------

def build_cases(data: Data) -> list[dict]:
    """Return the 25 evaluation cases with expected answers computed from the data."""
    cases: list[dict] = []

    def add(case_id: str, qtype: str, question: str, expected_answer: str,
            facts: list[dict], tools: list[dict], named_suppliers: Optional[list[str]] = None,
            expected_suppliers: Optional[list[str]] = None,
            list_question: bool = False) -> None:
        cases.append({
            "id": case_id, "type": qtype, "question": question,
            "expected_answer": expected_answer, "facts": facts, "expected_tools": tools,
            "refusal": qtype == "unanswerable",
            # True for "which suppliers ..." questions: scored strict (exact set of names)
            # and lenient (expected names present).
            "list_question": list_question,
            # Suppliers whose documents the answer needs (per-supplier chunk coverage check).
            "named_suppliers": named_suppliers or [],
            # Suppliers that belong in the answer.
            "expected_suppliers": expected_suppliers or [],
        })

    def list_case(case_id: str, qtype: str, question: str, names: list[str],
                  tools: list[dict]) -> None:
        if not names:
            sys.exit(f"{case_id}: no supplier matches; fix the question.")
        add(case_id, qtype, question, ", ".join(names),
            [text(n) for n in names], tools, expected_suppliers=names, list_question=True)

    # --- Simple graph lookups (6) ---------------------------------------------------
    # s1 to s4 are worded casually on purpose (lower case, slang, one typo in s3), the way
    # a real buyer types; the expected answers are the same as for the formal wording.
    names = supplier_names(matching_rows(
        data, product_rows(data, keyword="corrugated box"), located_in="Pune"))
    list_case("s1_pune_corrugated_box", "simple_graph",
              "any corrugated box suppliers in pune?", names,
              [call("find_suppliers", product_keyword="corrugated box", located_in_city="Pune")])

    names = supplier_names(matching_rows(
        data, product_rows(data, category="Office Furniture"), located_in="Hyderabad"))
    list_case("s2_hyderabad_furniture", "simple_graph",
              "office furniture vendors based in hyderabad?? need names", names,
              [call("find_suppliers", category="Office Furniture",
                    located_in_city="Hyderabad")])

    names = supplier_names(product_rows(data, keyword="safety goggle"))
    list_case("s3_safety_goggles", "simple_graph",
              "who sells saftey goggles", names,
              [call("find_suppliers", product_keyword="safety goggles")])

    names = supplier_names(matching_rows(
        data, product_rows(data, category="Pantry Supplies"), delivers_to="Delhi"))
    list_case("s4_pantry_to_delhi", "simple_graph",
              "can anyone send pantry stuff to delhi? which suppliers", names,
              [call("find_suppliers", category="Pantry Supplies", delivers_to_city="Delhi")])

    vices = product_rows(data, keyword="bench vice")
    cheapest = min(vices, key=lambda r: Decimal(r["unitPrice"]))
    add("s5_cheapest_bench_vice", "simple_graph",
        "What is the cheapest bench vice, and who sells it?",
        f"{cheapest['supplier']}, {cheapest['sku']} at INR {cheapest['unitPrice']} per unit "
        f"(list price)",
        [text(cheapest["supplier"]), number(cheapest["unitPrice"])],
        [call("find_suppliers", product_keyword="bench vice")],
        expected_suppliers=[cheapest["supplier"]])

    name = "Lumenhallow Lighting"
    certs = sorted(data.certs[name])
    rating = data.suppliers[name]["rating"]
    add("s6_lumenhallow_profile", "simple_graph",
        "Which certifications does Lumenhallow Lighting hold, and what is its rating?",
        f"{', '.join(certs)}; rating {rating}",
        [text(c) for c in certs] + [number(rating)],
        [call("get_supplier_profile", supplier_name=name)],
        expected_suppliers=[name])

    # --- Multi-hop graph (6) ---------------------------------------------------------
    names = supplier_names(matching_rows(
        data, product_rows(data, category="Packaging"), cert="ISO 9001",
        delivers_to="Chennai", max_days=5))
    list_case("m1_iso9001_packaging_chennai", "multi_hop_graph",
              "Which ISO 9001 certified packaging suppliers deliver to Chennai within 5 days?",
              names,
              [call("find_suppliers", category="Packaging", certification="ISO 9001",
                    delivers_to_city="Chennai", max_lead_days=5)])

    names = supplier_names(matching_rows(
        data, product_rows(data, category="Office Furniture"), cert="BIS",
        delivers_to="Pune"))
    list_case("m2_bis_furniture_pune", "multi_hop_graph",
              "Which BIS certified suppliers sell office furniture and deliver to Pune?", names,
              [call("find_suppliers", category="Office Furniture", certification="BIS",
                    delivers_to_city="Pune")])

    names = supplier_names(matching_rows(
        data, product_rows(data, category="Cleaning Supplies"), cert="ISO 14001",
        delivers_to="Hyderabad", max_days=5))
    list_case("m3_iso14001_cleaning_hyderabad", "multi_hop_graph",
              "Which ISO 14001 certified suppliers can deliver cleaning supplies to Hyderabad "
              "within 5 days?", names,
              [call("find_suppliers", category="Cleaning Supplies", certification="ISO 14001",
                    delivers_to_city="Hyderabad", max_lead_days=5)])

    names = supplier_names(matching_rows(
        data, product_rows(data, keyword="safety helmet"), delivers_to="Mumbai", max_days=3))
    list_case("m4_helmets_mumbai", "multi_hop_graph",
              "Which suppliers can deliver safety helmets to Mumbai within 3 days?", names,
              [call("find_suppliers", product_keyword="safety helmet",
                    delivers_to_city="Mumbai", max_lead_days=3)])

    names = supplier_names(matching_rows(
        data, product_rows(data, category="Electrical"), cert="OHSAS 18001",
        delivers_to="Bengaluru", max_days=2))
    list_case("m5_ohsas_electrical_bengaluru", "multi_hop_graph",
              "Which OHSAS 18001 certified suppliers sell electrical products and deliver to "
              "Bengaluru within 2 days?", names,
              [call("find_suppliers", category="Electrical", certification="OHSAS 18001",
                    delivers_to_city="Bengaluru", max_lead_days=2)])

    names = supplier_names(matching_rows(
        data, product_rows(data, keyword="cut-resistant safety glove"), delivers_to="Chennai",
        max_days=6, max_price=Decimal("125")))
    list_case("m6_gloves_chennai_under_125", "multi_hop_graph",
              "Which suppliers deliver cut-resistant safety gloves to Chennai within 6 days at "
              "a unit price under INR 125?", names,
              [call("find_suppliers", product_keyword="cut-resistant safety glove",
                    delivers_to_city="Chennai", max_lead_days=6, max_unit_price=125)])

    # --- Document questions (5) ------------------------------------------------------
    def policy(supplier: str, field: str) -> str:
        return data.policy[supplier][field]

    s = "Voltmarsh Electricals"
    w = int(policy(s, "warrantyMonths"))
    add("d1_voltmarsh_warranty", "document",
        "How long is the warranty from Voltmarsh Electricals?",
        f"{w} months ({policy(s, 'source')})",
        [months(w)],
        [call("search_documents", supplier_names=[s])],
        named_suppliers=[s], expected_suppliers=[s])

    s = "Sundarwick Pack Co"
    fee, ret = int(policy(s, "restockingPct")), int(policy(s, "returnDays"))
    add("d2_sundarwick_restocking", "document",
        "What restocking fee does Sundarwick Pack Co charge on returns, and how many days do "
        "I have to return goods?",
        f"{fee}% restocking fee; returns within {ret} days ({policy(s, 'source')})",
        [percent(fee), days(ret)],
        [call("search_documents", supplier_names=[s])],
        named_suppliers=[s], expected_suppliers=[s])

    s = "Papyrelle Supplies"
    terms = policy(s, "paymentTerms")
    add("d3_papyrelle_payment", "document",
        "What are the payment terms of Papyrelle Supplies?",
        f"{terms} ({policy(s, 'source')})",
        [text(terms)],
        [call("search_documents", supplier_names=[s])],
        named_suppliers=[s], expected_suppliers=[s])

    pair = ["Lumenhallow Lighting", "Ampersand Wireworks"]
    windows = [int(policy(p, "returnDays")) for p in pair]
    if windows[0] == windows[1]:
        sys.exit("d4: return windows are equal; pick suppliers with different values.")
    add("d4_compare_return_windows", "document",
        "Compare the return windows of Lumenhallow Lighting and Ampersand Wireworks.",
        f"{pair[0]} {windows[0]} days; {pair[1]} {windows[1]} days",
        [text(pair[0]), days(windows[0]), text(pair[1]), days(windows[1])],
        [call("search_documents", supplier_names=pair)],
        named_suppliers=pair, expected_suppliers=pair)

    trio = ["Ashgrove Workspaces", "Lindenmere Furnishings", "Marrowby Seating"]
    warranty = {p: int(policy(p, "warrantyMonths")) for p in trio}
    best = max(trio, key=lambda p: warranty[p])
    if sorted(warranty.values())[-1] == sorted(warranty.values())[-2]:
        sys.exit("d5: two suppliers share the longest warranty; pick others.")
    add("d5_longest_warranty_of_three", "document",
        "Which of Ashgrove Workspaces, Lindenmere Furnishings and Marrowby Seating gives the "
        "longest warranty?",
        f"{best} ({warranty[best]} months); others: "
        + ", ".join(f"{p} {warranty[p]} months" for p in trio if p != best),
        [text(best), months(warranty[best])],
        [call("search_documents", supplier_names=trio)],
        named_suppliers=trio, expected_suppliers=trio)

    # --- Mixed graph + documents + calculation (5) -----------------------------------
    qty = 2000
    rows = matching_rows(data, product_rows(data, keyword="corrugated box 3-ply"),
                         cert="ISO 9001", delivers_to="Chennai")
    by_list = min(rows, key=lambda r: Decimal(r["unitPrice"]))
    by_tier = min(rows, key=lambda r: quote(data, r["sku"], qty)["unit_price"])
    if by_list["sku"] != by_tier["sku"]:
        sys.exit("x1: cheapest differs at list price and at the 2,000 tier; reword.")
    s, sku = by_list["supplier"], by_list["sku"]
    q = quote(data, sku, qty)
    add("x1_cheapest_iso_box_chennai", "mixed",
        "Who is the cheapest ISO 9001 certified supplier of the 3-ply corrugated box that "
        "delivers to Chennai? Give me its payment terms and the price for 2,000 units.",
        f"{s} ({sku}); {policy(s, 'paymentTerms')}; 2,000 units at INR {q['unit_price']} = "
        f"INR {money(q['total'])} (saving INR {money(q['saving'])})",
        [text(s), text(policy(s, "paymentTerms")), number(q["total"])],
        [call("find_suppliers", product_keyword="corrugated box", certification="ISO 9001",
              delivers_to_city="Chennai", min_qty=qty),
         call("search_documents", supplier_names=[s]),
         call("calculate_bulk_price", sku=sku, quantity=qty)],
        named_suppliers=[s], expected_suppliers=[s])

    qty = 1000
    rows = matching_rows(data, product_rows(data, keyword="toilet cleaner"), located_in="Pune")
    best_row = min(rows, key=lambda r: Decimal(r["unitPrice"]))
    s, sku = best_row["supplier"], best_row["sku"]
    q = quote(data, sku, qty)
    ret, fee = int(policy(s, "returnDays")), int(policy(s, "restockingPct"))
    add("x2_pune_toilet_cleaner", "mixed",
        "Which supplier based in Pune sells toilet cleaner at the lowest price? Tell me its "
        "return policy and the cost of 1,000 units.",
        f"{s} ({sku}, list INR {best_row['unitPrice']}); returns within {ret} days, "
        f"restocking fee {fee}%; 1,000 units at INR {q['unit_price']} = INR {money(q['total'])}",
        [text(s), days(ret), number(q["total"])],
        [call("find_suppliers", product_keyword="toilet cleaner", located_in_city="Pune"),
         call("search_documents", supplier_names=[s]),
         call("calculate_bulk_price", sku=sku, quantity=qty)],
        named_suppliers=[s], expected_suppliers=[s])

    qty = 300
    rows = matching_rows(data, product_rows(data, keyword="a4 copier paper"),
                         delivers_to="Delhi")
    fastest = sorted(rows, key=lambda r: data.lead_days[(r["supplier"], "Delhi")])
    if len(fastest) > 1 and (data.lead_days[(fastest[0]["supplier"], "Delhi")]
                             == data.lead_days[(fastest[1]["supplier"], "Delhi")]):
        sys.exit("x3: tie on fastest delivery; reword.")
    s, sku = fastest[0]["supplier"], fastest[0]["sku"]
    q = quote(data, sku, qty)
    lead = data.lead_days[(s, "Delhi")]
    add("x3_fastest_a4_paper_delhi", "mixed",
        "Which supplier delivers A4 copier paper to Delhi fastest? Give me its payment terms "
        "and the total for 300 packs.",
        f"{s} ({sku}, {lead} day to Delhi); {policy(s, 'paymentTerms')}; 300 packs at INR "
        f"{q['unit_price']} = INR {money(q['total'])}",
        [text(s), text(policy(s, "paymentTerms")), number(q["total"])],
        [call("find_suppliers", product_keyword="a4 copier paper", delivers_to_city="Delhi"),
         call("search_documents", supplier_names=[s]),
         call("calculate_bulk_price", sku=sku, quantity=qty)],
        named_suppliers=[s], expected_suppliers=[s])

    qty = 150
    rows = product_rows(data, keyword="executive desk")
    if len(rows) != 1:
        sys.exit("x4: expected exactly one executive desk product.")
    s, sku = rows[0]["supplier"], rows[0]["sku"]
    q = quote(data, sku, qty)
    if not q["below_minimum"]:
        sys.exit("x4: 150 is not below the minimum order; reword.")
    w = int(policy(s, "warrantyMonths"))
    add("x4_desks_below_minimum", "mixed",
        "I need 150 Executive Desks 1.5 m. Who sells them, what warranty do they give, and "
        "what would 150 cost?",
        f"{s} ({sku}); {w}-month warranty; 150 is below the minimum order of "
        f"{q['min_order']} units, so no price for 150",
        [text(s), months(w), text("minimum"), number(q["min_order"])],
        [call("find_suppliers", product_keyword="executive desk"),
         call("search_documents", supplier_names=[s]),
         call("calculate_bulk_price", sku=sku, quantity=qty)],
        named_suppliers=[s], expected_suppliers=[s])

    qty = 1000
    rows = matching_rows(data, product_rows(data, keyword="high-visibility vest"),
                         delivers_to="Bengaluru")
    fastest = sorted(rows, key=lambda r: data.lead_days[(r["supplier"], "Bengaluru")])
    if len(fastest) > 1 and (data.lead_days[(fastest[0]["supplier"], "Bengaluru")]
                             == data.lead_days[(fastest[1]["supplier"], "Bengaluru")]):
        sys.exit("x5: tie on fastest delivery; reword.")
    s, sku = fastest[0]["supplier"], fastest[0]["sku"]
    q = quote(data, sku, qty)
    fee = int(policy(s, "restockingPct"))
    fee_fact = ({"regex": r"no restocking fee|\b0\s*%|zero", "label": "no restocking fee"}
                if fee == 0 else percent(fee))
    add("x5_fastest_vests_bengaluru", "mixed",
        "Which supplier delivers high-visibility vests to Bengaluru fastest? Give its "
        "restocking fee and the cost of 1,000 vests with the saving against list price.",
        f"{s} ({sku}, {data.lead_days[(s, 'Bengaluru')]} days); restocking fee {fee}%; 1,000 "
        f"at INR {q['unit_price']} = INR {money(q['total'])}, saving INR {money(q['saving'])}",
        [text(s), fee_fact, number(q["total"]), number(q["saving"])],
        [call("find_suppliers", product_keyword="high-visibility vest",
              delivers_to_city="Bengaluru"),
         call("search_documents", supplier_names=[s]),
         call("calculate_bulk_price", sku=sku, quantity=qty)],
        named_suppliers=[s], expected_suppliers=[s])

    # --- Unanswerable (3) ------------------------------------------------------------
    refusal_answer = "The answer was not found in the data. Sources: none"
    add("u1_drone_installation", "unanswerable",
        "Which supplier offers free installation for drones?", refusal_answer, [], [])
    add("u2_kolkata_delivery", "unanswerable",
        "Which suppliers deliver office chairs to Kolkata?", refusal_answer, [], [])
    add("u3_quillfern_revenue", "unanswerable",
        "What is Quillfern Packaging's annual revenue?", refusal_answer, [], [])

    return cases


# ---------------------------------------------------------------------------
# Checks and output
# ---------------------------------------------------------------------------

def check_mix(cases: list[dict]) -> None:
    """Stop if the case count per type differs from SPEC section 8 or ids repeat."""
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["type"]] = counts.get(case["type"], 0) + 1
    if counts != TYPE_COUNTS:
        sys.exit(f"Question mix {counts} does not match SPEC section 8 {TYPE_COUNTS}.")
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        sys.exit("Duplicate case ids.")


def to_eval_set(cases: list[dict]) -> EvalSet:
    """Turn the cases into an ADK EvalSet (one single-turn conversation per case)."""
    eval_cases = []
    for case in cases:
        invocation = Invocation(
            invocation_id=f"{case['id']}-1",
            user_content=types.Content(role="user", parts=[types.Part(text=case["question"])]),
            final_response=types.Content(role="model",
                                         parts=[types.Part(text=case["expected_answer"])]),
            intermediate_data=IntermediateData(tool_uses=[
                types.FunctionCall(name=t["name"], args=t["args"])
                for t in case["expected_tools"]]),
        )
        eval_cases.append(EvalCase(
            eval_id=case["id"], conversation=[invocation],
            session_input=SessionInput(app_name=APP_NAME, user_id="eval")))
    return EvalSet(
        eval_set_id="procurement",
        name="Procurement agent evaluation (25 questions)",
        description="SPEC section 8 mix. Expected answers computed from data/output/ by "
                    f"eval/build_evalset.py. Frozen on {FROZEN_ON}; single-turn questions.",
        eval_cases=eval_cases)


def to_answer_key(cases: list[dict], data: Data) -> dict:
    """The facts and checks eval/score.py needs, keyed by case id.

    `all_suppliers` lets the scorer find supplier names in an answer (strict scoring of
    list questions) without reading data/output/ itself.
    """
    return {
        "frozen_on": FROZEN_ON,
        "note": "Computed from data/output/ by eval/build_evalset.py. Do not edit by hand.",
        "all_suppliers": sorted(data.suppliers),
        "cases": {case["id"]: {k: v for k, v in case.items() if k != "id"} for case in cases},
    }


def fact_label(fact: dict) -> str:
    """Short readable form of a fact."""
    return fact.get("label") or fact.get("text") or fact.get("number", "")


def show(cases: list[dict]) -> None:
    """Print every question with its expected answer, key facts and expected tools."""
    for case in cases:
        tools = " -> ".join(t["name"] for t in case["expected_tools"]) or "(any or none)"
        facts = "; ".join(fact_label(f) for f in case["facts"]) or "refusal ('not found')"
        print(f"[{case['id']}] ({case['type']})")
        print(f"  Q: {case['question']}")
        print(f"  Expected: {case['expected_answer']}")
        print(f"  Key facts: {facts}")
        print(f"  Tools: {tools}")
        print()


def main() -> None:
    """Build, check and write (or only show) the frozen evaluation set."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", action="store_true", help="print only, write nothing")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing files (unfreezes the set; avoid after run 1)")
    args = parser.parse_args()

    data = Data()
    cases = build_cases(data)
    check_mix(cases)
    if args.show:
        show(cases)
        return

    for path in (EVALSET_PATH, ANSWER_KEY_PATH):
        if path.exists() and path.stat().st_size > 0 and not args.force:
            sys.exit(f"{path.name} already exists and is frozen. Use --force only before run 1.")

    eval_set = to_eval_set(cases)
    EVALSET_PATH.write_text(eval_set.model_dump_json(indent=2, exclude_none=True,
                                                     by_alias=True) + "\n", encoding="utf-8")
    ANSWER_KEY_PATH.write_text(json.dumps(to_answer_key(cases, data), indent=2) + "\n",
                               encoding="utf-8")
    # Read the file back with ADK's own model to prove it is a valid EvalSet.
    reloaded = EvalSet.model_validate_json(EVALSET_PATH.read_text(encoding="utf-8"))
    print(f"Wrote {EVALSET_PATH.name} ({len(reloaded.eval_cases)} cases, valid ADK EvalSet) "
          f"and {ANSWER_KEY_PATH.name}.")
    show(cases)


if __name__ == "__main__":
    main()
