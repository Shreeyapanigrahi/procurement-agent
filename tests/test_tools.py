"""Step 5 tests: the five agent tools, run against the loaded sample data.

Needs the graph from `python data/load_graph.py --write`. Run: pytest tests/test_tools.py -s

Gemini use: ONLY `search_documents` embeds text. The fixture below wraps `db.embed_text` so
the first real call goes to Gemini and every later call in this file reuses that vector.
Whole file = 1 Gemini embedding request (0 if you run only the other tests).
"""

import re

import pytest

from procurement_agent import db, queries, tools

SEARCH_QUESTION = "return policy and payment terms"
QUILLFERN = "Quillfern Packaging"  # sample data: SKU PKG-001, MOQ 100, 5,000+ tier 14.96


@pytest.fixture(scope="module", autouse=True)
def close_driver():
    """Close the Neo4j connection after this file's tests."""
    yield
    db.close()


@pytest.fixture(scope="module")
def embed_calls():
    """Count Gemini embedding requests and reuse the first vector for the whole file."""
    real_embed = db.embed_text
    state = {"calls": 0, "vector": None}

    def counting_embed(text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        assert task_type == "RETRIEVAL_QUERY"  # searches use the query task type
        if state["vector"] is None:
            state["calls"] += 1
            state["vector"] = real_embed(text, task_type=task_type)
        return state["vector"]

    patch = pytest.MonkeyPatch()
    patch.setattr(db, "embed_text", counting_embed)
    yield state
    patch.undo()


# ------------------------------------------------------------------- find_suppliers


def test_find_suppliers_q1_product_keyword_and_head_office_city() -> None:
    """Demo Q1: corrugated boxes from suppliers based in Pune."""
    result = tools.find_suppliers(product_keyword="corrugated box", located_in_city="Pune")
    assert result["matching_suppliers"] == [QUILLFERN, "Brindlemoor Cartons"]
    assert all("corrugated box" in row["product"].lower() for row in result["suppliers"])
    assert "lead_days" not in result["suppliers"][0]  # no delivery city asked for


def test_find_suppliers_q2_certification_delivery_and_lead_time() -> None:
    """Demo Q2: ISO 9001 packaging suppliers delivering to Chennai within 5 days."""
    result = tools.find_suppliers(category="Packaging", certification="ISO 9001",
                                  delivers_to_city="Chennai", max_lead_days=5)
    assert set(result["matching_suppliers"]) == {
        QUILLFERN, "Sundarwick Pack Co", "Oakhollis Containers"}
    assert all(row["lead_days"] <= 5 for row in result["suppliers"])


def test_find_suppliers_gives_what_q3_needs_to_pick_the_cheapest() -> None:
    """Rows carry list price and tiers, and the cheapest corrugated box comes first."""
    result = tools.find_suppliers(category="Packaging", product_keyword="corrugated box",
                                  certification="ISO 9001", delivers_to_city="Chennai",
                                  max_lead_days=5)
    first = result["suppliers"][0]
    assert first["supplier"] == QUILLFERN
    assert first["list_price"] == 18.7
    assert first["price_tiers"][-1] == {"min_qty": 5000, "unit_price": 14.96}
    prices = [row["unit_price"] for row in result["suppliers"]]
    assert prices == sorted(prices)


def test_find_suppliers_prices_at_the_requested_quantity() -> None:
    """With min_qty the unit price is the tier price, and the row says if MOQ is met."""
    result = tools.find_suppliers(product_keyword="corrugated box", located_in_city="Pune",
                                  min_qty=5000)
    quillfern = next(r for r in result["suppliers"] if r["supplier"] == QUILLFERN)
    assert quillfern["unit_price"] == 14.96
    assert quillfern["meets_min_order"] is True
    assert "5000" in result["price_basis"]


def test_find_suppliers_max_unit_price_filters_on_the_price_used() -> None:
    """max_unit_price is compared with the price shown (list price when no quantity)."""
    result = tools.find_suppliers(product_keyword="corrugated box", max_unit_price=20)
    assert result["suppliers"]
    assert all(row["unit_price"] <= 20 for row in result["suppliers"])


def test_find_suppliers_returns_at_most_10_rows_in_a_fixed_order() -> None:
    """A wide search is cut to 10 rows, says so, is sorted by price, and repeats exactly."""
    first = tools.find_suppliers(category="Packaging")
    second = tools.find_suppliers(category="Packaging")
    assert len(first["suppliers"]) == 10
    assert first["truncated"] is True and first["total_matches"] > 10
    prices = [row["unit_price"] for row in first["suppliers"]]
    assert prices == sorted(prices)
    assert first == second  # repeatable, so evaluation runs compare like with like


def test_find_suppliers_max_lead_days_requires_delivery_city() -> None:
    """max_lead_days without delivers_to_city is a clear error, not a silent wrong answer."""
    result = tools.find_suppliers(category="Packaging", max_lead_days=5)
    assert "error" in result and "delivers_to_city" in result["error"]


def test_find_suppliers_needs_category_or_keyword() -> None:
    """With neither category nor product_keyword the tool asks for one."""
    assert "error" in tools.find_suppliers(located_in_city="Pune")


def test_find_suppliers_not_found_explains_unknown_values() -> None:
    """Q6-style: drones match nothing; an unknown city is named in the explanation."""
    drones = tools.find_suppliers(product_keyword="drone")
    assert drones["suppliers"] == [] and drones["total_matches"] == 0
    bad_city = tools.find_suppliers(category="Packaging", delivers_to_city="Atlantis")
    assert bad_city["suppliers"] == []
    assert "delivers_to_city" in bad_city["unknown_filter_values"]
    assert "valid_categories" not in bad_city  # case 1: the unknown value is the problem


def test_find_suppliers_keyword_words_match_in_any_order() -> None:
    """Every keyword word must appear in the product name, in any order (Step 8 fix)."""
    reordered = tools.find_suppliers(product_keyword="5-ply corrugated box")
    assert {row["product"] for row in reordered["suppliers"]} == {
        "Corrugated Box 5-Ply 18x14x12 in"}
    three_ply = tools.find_suppliers(product_keyword="3-ply box", located_in_city="Pune")
    assert three_ply["matching_suppliers"] == [QUILLFERN, "Brindlemoor Cartons"]
    # A word that is in no product name still excludes everything (AND, not OR).
    assert tools.find_suppliers(product_keyword="corrugated drone")["suppliers"] == []


def test_find_suppliers_empty_keyword_suggests_a_category() -> None:
    """Case 2: the keyword matches no product, so the categories come back with a hint."""
    result = tools.find_suppliers(product_keyword="stationery items")
    assert result["suppliers"] == []
    assert "Stationery" in result["valid_categories"]
    assert "retry ONCE with that category" in result["message"]


def test_find_suppliers_empty_because_of_other_filters_says_not_found() -> None:
    """Case 3: helmets exist, but none reach Mumbai within 1 day: no retry hint."""
    result = tools.find_suppliers(product_keyword="safety helmet", delivers_to_city="Mumbai",
                                  max_lead_days=1)
    assert result["suppliers"] == []
    assert "valid_categories" not in result
    assert "not found" in result["message"] and "do not drop a filter" in result["message"]


# ------------------------------------------------------------- get_supplier_profile


def test_get_supplier_profile_returns_graph_facts() -> None:
    """The profile has rating, certifications, delivery cities and products with tiers."""
    profile = tools.get_supplier_profile(QUILLFERN.lower())  # case does not matter
    assert profile["name"] == QUILLFERN
    assert profile["located_in"] == "Pune"
    assert "ISO 9001" in profile["certifications"]
    assert {"city": "Chennai", "lead_days": 4} in profile["delivers_to"]
    assert len(profile["products"]) == 4
    assert profile["products"][0]["sku"] == "PKG-001"


def test_get_supplier_profile_not_found() -> None:
    """An unknown supplier returns an error plus the real names."""
    result = tools.get_supplier_profile("Nope Industries")
    assert "error" in result and QUILLFERN in result["known_suppliers"]


# ---------------------------------------------------------------- search_documents


def test_search_documents_filtered_to_one_supplier(embed_calls: dict) -> None:
    """Graph-filtered search: only that supplier's chunks, max 4, with source and score."""
    result = tools.search_documents(SEARCH_QUESTION, supplier_names=[QUILLFERN.upper()])
    print(f"\nGemini embedding requests so far in this file: {embed_calls['calls']}")
    assert 1 <= len(result["chunks"]) <= 4
    assert all(c["supplier"] == QUILLFERN for c in result["chunks"])
    assert all(c["source"].endswith("_policy.txt") for c in result["chunks"])
    assert any("14 days" in c["text"] for c in result["chunks"])  # Quillfern's returns window


def test_search_documents_without_filter_returns_4_chunks(embed_calls: dict) -> None:
    """With no supplier list, all documents are searched and 4 chunks come back."""
    result = tools.search_documents(SEARCH_QUESTION)
    assert len(result["chunks"]) == 4
    assert result["searched"] == "all suppliers"


def test_search_documents_unknown_supplier_costs_no_gemini_request(embed_calls: dict) -> None:
    """A wrong supplier name is rejected BEFORE embedding, so no request is spent."""
    before = embed_calls["calls"]
    result = tools.search_documents(SEARCH_QUESTION, supplier_names=["Nope Industries"])
    assert "error" in result and "known_suppliers" in result
    assert embed_calls["calls"] == before


def test_search_documents_empty_question() -> None:
    """An empty question is an error (and never reaches Gemini)."""
    assert "error" in tools.search_documents("   ")


def test_whole_file_used_at_most_one_gemini_request(embed_calls: dict) -> None:
    """Keeps the free-tier promise made before running: at most 1 embedding request."""
    assert embed_calls["calls"] <= 1


# ----------------------------------------------------------- calculate_bulk_price


def test_calculate_bulk_price_demo_q4() -> None:
    """Demo Q4: 5,000 boxes = INR 74,800 against INR 93,500 at list price, saving 18,700."""
    result = tools.calculate_bulk_price("PKG-001", 5000)
    assert result["unit_price"] == 14.96
    assert result["tier_applied_from_qty"] == 5000
    assert result["total"] == 74800.0
    assert result["total_at_list_price"] == 93500.0
    assert result["saving_vs_list_price"] == 18700.0


def test_calculate_bulk_price_uses_the_highest_tier_not_above_quantity() -> None:
    """3,000 units sit between the 1,000 and 5,000 tiers, so the 1,000 tier applies."""
    result = tools.calculate_bulk_price("pkg-001", 3000)  # SKU case does not matter
    assert result["unit_price"] == 16.46 and result["tier_applied_from_qty"] == 1000


def test_calculate_bulk_price_list_price_when_no_tier_reached() -> None:
    """Brindlemoor PKG-005: MOQ 500 but the first tier is 1,000, so 600 units pay list price."""
    result = tools.calculate_bulk_price("PKG-005", 600)
    assert result["unit_price"] == result["list_price"] == 25.58
    assert result["tier_applied_from_qty"] is None
    assert result["saving_vs_list_price"] == 0.0


def test_calculate_bulk_price_below_minimum_order_quantity() -> None:
    """Below the minimum the tool refuses and states the minimum (SPEC 6.1 rule 5)."""
    result = tools.calculate_bulk_price("PKG-001", 50)
    assert result["below_minimum"] is True
    assert result["minimum_order_qty"] == 100
    assert "100" in result["error"]


def test_calculate_bulk_price_not_found_and_bad_quantity() -> None:
    """Unknown SKU and a non-positive quantity both return errors, never exceptions."""
    assert "error" in tools.calculate_bulk_price("ZZZ-999", 100)
    assert "error" in tools.calculate_bulk_price("PKG-001", 0)


# --------------------------------------------------------------- draft_purchase_order


def test_draft_purchase_order_demo_q5() -> None:
    """Demo Q5: a PO for 5,000 boxes to Chennai, clearly marked as a draft."""
    result = tools.draft_purchase_order(QUILLFERN, "PKG-001", 5000, "chennai")
    assert result["status"] == "DRAFT, not sent"
    assert result["total"] == 74800.0 and result["lead_days"] == 4
    assert result["delivery_city"] == "Chennai"
    assert "DRAFT, not sent" in result["po_text"]
    assert "74,800.00" in result["po_text"]


def test_draft_purchase_order_checks_fail_with_clear_errors() -> None:
    """Below minimum, wrong supplier, city not served and unknown SKU are all rejected."""
    below = tools.draft_purchase_order(QUILLFERN, "PKG-001", 50, "Chennai")
    assert below["below_minimum"] is True and "po_text" not in below
    wrong = tools.draft_purchase_order("Brindlemoor Cartons", "PKG-001", 5000, "Chennai")
    assert wrong["sold_by"] == QUILLFERN
    far = tools.draft_purchase_order(QUILLFERN, "PKG-001", 5000, "Delhi")
    assert "Delhi" in far["error"] and "Chennai" in far["delivers_to"]
    assert "error" in tools.draft_purchase_order(QUILLFERN, "ZZZ-999", 5000, "Chennai")


# ------------------------------------------------------------------ cross-cutting rules


def test_tools_never_raise_when_the_database_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLAUDE.md: tools return an error dict instead of raising."""
    def broken(*_args, **_kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(db, "run_query", broken)
    assert "error" in tools.find_suppliers(category="Packaging")
    assert "error" in tools.get_supplier_profile(QUILLFERN)
    assert "error" in tools.calculate_bulk_price("PKG-001", 500)
    assert "error" in tools.draft_purchase_order(QUILLFERN, "PKG-001", 500, "Chennai")
    assert "error" in tools.search_documents("returns", [QUILLFERN])


def test_all_queries_are_read_only() -> None:
    """Agent tools must not write: no write keyword appears in any query string."""
    write_words = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD)\b")
    texts = {name: value for name, value in vars(queries).items()
             if name.isupper() and isinstance(value, str) and "\n" in value}
    assert len(texts) >= 9  # the document and graph queries are all being checked
    for name, cypher in texts.items():
        assert not write_words.search(cypher), f"{name} contains a write keyword"
