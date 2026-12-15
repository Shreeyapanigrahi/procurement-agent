"""Step 4 test: vector search over the supplier policy chunks.

Needs the graph loaded with `python data/load_graph.py --write`. Run with output visible:
    pytest tests/test_vector_search.py -s

The question is embedded ONCE per test run (1 Gemini request) and reused by both searches.
"""

import pytest

from procurement_agent import db
from procurement_agent.queries import (SEARCH_CHUNKS, SEARCH_CHUNKS_FOR_SUPPLIER,
                                        VECTOR_INDEX_NAME)

QUESTION = "return policy"
SUPPLIER = "Quillfern Packaging"  # sample data: returns accepted within 14 days, no fee
TOP_K = 5


def show(title: str, rows: list[dict]) -> None:
    """Print search results so a person can read them (visible with `pytest -s`)."""
    print(f"\n{title}")
    for row in rows:
        snippet = row["text"].replace("\n", " ")[:110]
        print(f"  {row['score']:.3f}  {row['supplier']:<24} {row['source']}  | {snippet}...")


@pytest.fixture(scope="module")
def question_vector() -> list[float]:
    """Embed the question once, with task type RETRIEVAL_QUERY (the partner of RETRIEVAL_DOCUMENT)."""
    return db.embed_text(QUESTION, task_type="RETRIEVAL_QUERY")


@pytest.fixture(scope="module", autouse=True)
def close_driver():
    """Close the Neo4j connection after the tests."""
    yield
    db.close()


def test_search_all_suppliers_finds_return_policies(question_vector: list[float]) -> None:
    """A search over all chunks should return return-policy text, each tied to its own supplier."""
    rows = db.run_query(SEARCH_CHUNKS, {
        "index_name": VECTOR_INDEX_NAME, "top_k": TOP_K, "embedding": question_vector})
    show(f'Search all suppliers: "{QUESTION}"', rows)
    assert len(rows) == TOP_K
    # The right supplier: every chunk's text names the supplier it is linked to.
    assert all(row["supplier"] in row["text"] for row in rows)
    # Relevant: the best chunk is about returns.
    assert "returns" in rows[0]["text"].lower()


def test_search_one_supplier_stays_within_that_supplier(question_vector: list[float]) -> None:
    """The graph-filtered search sees only one supplier's chunks and ranks its returns text first."""
    rows = db.run_query(SEARCH_CHUNKS_FOR_SUPPLIER, {
        "supplier": SUPPLIER, "top_k": TOP_K, "embedding": question_vector})
    show(f'Search only {SUPPLIER}: "{QUESTION}"', rows)
    assert len(rows) == 3  # this supplier's document was split into 3 chunks
    assert all(row["supplier"] == SUPPLIER for row in rows)
    assert "14 days" in rows[0]["text"]  # the returns window in Quillfern's policy
