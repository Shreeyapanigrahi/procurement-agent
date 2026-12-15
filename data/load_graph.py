"""Load the sample data from data/output/ into Neo4j (SPEC 5.2, 5.3 and 5.4 steps 2 and 3).

Run from the repo root:
    python data/load_graph.py            # DRY RUN: shows the plan, writes nothing
    python data/load_graph.py --write    # creates constraints, nodes and relationships

Safe to run twice: every write uses MERGE, so a second run adds nothing.
This script never deletes anything. No chunks or embeddings yet (Step 4), and no Gemini calls.
This is the ONLY file that writes to Neo4j; agent tools are read-only.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

# Allow `import procurement_agent` when this file is run as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from procurement_agent import db  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# ---------------------------------------------------------------------------
# Write Cypher. Every value comes in through the $rows parameter, never through
# string building. Labels and relationship types are fixed text, as Neo4j requires.
# UNWIND turns the list in $rows into one row per record.
# MERGE = "find it, or create it if missing", which is what makes re-runs safe.
# ---------------------------------------------------------------------------

CONSTRAINTS: list[str] = [
    "CREATE CONSTRAINT supplier_name_unique IF NOT EXISTS "
    "FOR (n:Supplier) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT product_sku_unique IF NOT EXISTS "
    "FOR (n:Product) REQUIRE n.sku IS UNIQUE",
    "CREATE CONSTRAINT category_name_unique IF NOT EXISTS "
    "FOR (n:Category) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT city_name_unique IF NOT EXISTS "
    "FOR (n:City) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT certification_name_unique IF NOT EXISTS "
    "FOR (n:Certification) REQUIRE n.name IS UNIQUE",
]

MERGE_CATEGORIES = "UNWIND $rows AS row MERGE (c:Category {name: row.name})"

MERGE_CITIES = (
    "UNWIND $rows AS row MERGE (c:City {name: row.name}) SET c.state = row.state"
)

MERGE_CERTIFICATIONS = "UNWIND $rows AS row MERGE (c:Certification {name: row.name})"

MERGE_SUPPLIERS = (
    "UNWIND $rows AS row MERGE (s:Supplier {name: row.name}) "
    "SET s.rating = row.rating, s.foundedYear = row.foundedYear"
)

MERGE_PRODUCTS = (
    "UNWIND $rows AS row MERGE (p:Product {sku: row.sku}) "
    "SET p.name = row.name, p.unitPrice = row.unitPrice, p.minOrderQty = row.minOrderQty"
)

MERGE_SUPPLIES = (
    "UNWIND $rows AS row "
    "MATCH (s:Supplier {name: row.supplier}) MATCH (p:Product {sku: row.sku}) "
    "MERGE (s)-[:SUPPLIES]->(p) RETURN count(*) AS matched"
)

MERGE_IN_CATEGORY = (
    "UNWIND $rows AS row "
    "MATCH (p:Product {sku: row.sku}) MATCH (c:Category {name: row.category}) "
    "MERGE (p)-[:IN_CATEGORY]->(c) RETURN count(*) AS matched"
)

MERGE_LOCATED_IN = (
    "UNWIND $rows AS row "
    "MATCH (s:Supplier {name: row.name}) MATCH (c:City {name: row.city}) "
    "MERGE (s)-[:LOCATED_IN]->(c) RETURN count(*) AS matched"
)

MERGE_DELIVERS_TO = (
    "UNWIND $rows AS row "
    "MATCH (s:Supplier {name: row.supplier}) MATCH (c:City {name: row.city}) "
    "MERGE (s)-[d:DELIVERS_TO]->(c) SET d.leadDays = row.leadDays RETURN count(*) AS matched"
)

MERGE_HOLDS = (
    "UNWIND $rows AS row "
    "MATCH (s:Supplier {name: row.supplier}) MATCH (c:Certification {name: row.certification}) "
    "MERGE (s)-[:HOLDS]->(c) RETURN count(*) AS matched"
)

# PriceTier has no unique property of its own. A tier is identified by its product plus
# its minQty, so MERGE the whole pattern: a second run finds the same tier and adds nothing.
MERGE_PRICE_TIERS = (
    "UNWIND $rows AS row "
    "MATCH (p:Product {sku: row.sku}) "
    "MERGE (p)-[:HAS_TIER]->(t:PriceTier {minQty: row.minQty}) "
    "SET t.unitPrice = row.unitPrice RETURN count(*) AS matched"
)

# Read-only count queries (used by the dry run and for the before/after comparison).
COUNT_NODES = "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS total"
COUNT_RELATIONSHIPS = "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS total"

# What each write step is called, which Cypher it runs, and which CSV rows it uses.
# Order matters: nodes first, then the relationships that connect them.
NODE_LABELS = ["Supplier", "Product", "Category", "City", "Certification", "PriceTier"]
REL_TYPES = ["SUPPLIES", "IN_CATEGORY", "LOCATED_IN", "DELIVERS_TO", "HOLDS", "HAS_TIER"]


def redact(message: str) -> str:
    """Replace any configuration value found in an error message with its variable name."""
    for name in db.ENV_VARIABLE_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            message = message.replace(value, f"<{name}>")
    return message


def read_csv(name: str) -> list[dict]:
    """Read data/output/<name>.csv into a list of dicts (all values are text)."""
    path = OUTPUT_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/generate.py` first.")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_data() -> dict[str, list[dict]]:
    """Read every CSV and convert numeric columns, so Neo4j stores numbers not text.

    Returns a dict of row lists, keyed by the same names the plan uses.
    """
    data = {name: read_csv(name) for name in (
        "categories", "cities", "certifications", "suppliers", "products",
        "supplier_certifications", "supplier_delivery", "price_tiers",
    )}
    for row in data["suppliers"]:
        row["rating"] = float(row["rating"])
        row["foundedYear"] = int(row["foundedYear"])
    for row in data["products"]:
        row["unitPrice"] = float(row["unitPrice"])
        row["minOrderQty"] = int(row["minOrderQty"])
    for row in data["supplier_delivery"]:
        row["leadDays"] = int(row["leadDays"])
    for row in data["price_tiers"]:
        row["minQty"] = int(row["minQty"])
        row["unitPrice"] = float(row["unitPrice"])
    return data


def validate(data: dict[str, list[dict]]) -> list[str]:
    """Check every reference between files and return a list of problems (empty = OK).

    A MATCH on a missing node would silently skip its row, so catch that before writing.
    """
    problems: list[str] = []
    suppliers = {r["name"] for r in data["suppliers"]}
    cities = {r["name"] for r in data["cities"]}
    categories = {r["name"] for r in data["categories"]}
    certifications = {r["name"] for r in data["certifications"]}
    skus = {r["sku"] for r in data["products"]}

    def check(rows: list[dict], column: str, allowed: set[str], where: str) -> None:
        for row in rows:
            if row[column] not in allowed:
                problems.append(f"{where}: unknown {column} {row[column]!r}")

    check(data["suppliers"], "city", cities, "suppliers.csv")
    check(data["products"], "supplier", suppliers, "products.csv")
    check(data["products"], "category", categories, "products.csv")
    check(data["supplier_certifications"], "supplier", suppliers, "supplier_certifications.csv")
    check(data["supplier_certifications"], "certification", certifications,
          "supplier_certifications.csv")
    check(data["supplier_delivery"], "supplier", suppliers, "supplier_delivery.csv")
    check(data["supplier_delivery"], "city", cities, "supplier_delivery.csv")
    check(data["price_tiers"], "sku", skus, "price_tiers.csv")

    # Keys the graph treats as unique must be unique in the files too.
    for label, rows, key in (
        ("suppliers.csv", data["suppliers"], ("name",)),
        ("products.csv", data["products"], ("sku",)),
        ("price_tiers.csv", data["price_tiers"], ("sku", "minQty")),
        ("supplier_delivery.csv", data["supplier_delivery"], ("supplier", "city")),
        ("supplier_certifications.csv", data["supplier_certifications"],
         ("supplier", "certification")),
    ):
        keys = [tuple(r[k] for k in key) for r in rows]
        if len(keys) != len(set(keys)):
            problems.append(f"{label}: duplicate {'+'.join(key)}")
    return problems


def expected_counts(data: dict[str, list[dict]]) -> tuple[dict[str, int], dict[str, int]]:
    """Return (nodes per label, relationships per type) that a full load should produce."""
    nodes = {
        "Supplier": len(data["suppliers"]),
        "Product": len(data["products"]),
        "Category": len(data["categories"]),
        "City": len(data["cities"]),
        "Certification": len(data["certifications"]),
        "PriceTier": len(data["price_tiers"]),
    }
    rels = {
        "SUPPLIES": len(data["products"]),
        "IN_CATEGORY": len(data["products"]),
        "LOCATED_IN": len(data["suppliers"]),
        "DELIVERS_TO": len(data["supplier_delivery"]),
        "HOLDS": len(data["supplier_certifications"]),
        "HAS_TIER": len(data["price_tiers"]),
    }
    return nodes, rels


def current_counts() -> tuple[dict[str, int], dict[str, int]]:
    """Read-only: return (nodes per label, relationships per type) now in the database."""
    nodes = {r["label"]: r["total"] for r in db.run_query(COUNT_NODES)}
    rels = {r["type"]: r["total"] for r in db.run_query(COUNT_RELATIONSHIPS)}
    return nodes, rels


def print_table(title: str, names: list[str], columns: dict[str, dict[str, int]]) -> None:
    """Print one table: a row per name, one column per entry in `columns`."""
    headers = list(columns)
    print(f"\n{title}")
    print(f"  {'':<15}" + "".join(f"{h:>12}" for h in headers))
    for name in names:
        print(f"  {name:<15}" + "".join(f"{columns[h].get(name, 0):>12}" for h in headers))
    print(f"  {'TOTAL':<15}" + "".join(
        f"{sum(columns[h].get(n, 0) for n in names):>12}" for h in headers))


def write_all(data: dict[str, list[dict]]) -> None:
    """Create the constraints, then MERGE all nodes, then all relationships."""
    for statement in CONSTRAINTS:
        db.run_query(statement)
    print(f"Constraints ensured: {len(CONSTRAINTS)}")

    steps = [
        ("Category nodes", MERGE_CATEGORIES, "categories"),
        ("City nodes", MERGE_CITIES, "cities"),
        ("Certification nodes", MERGE_CERTIFICATIONS, "certifications"),
        ("Supplier nodes", MERGE_SUPPLIERS, "suppliers"),
        ("Product nodes", MERGE_PRODUCTS, "products"),
        ("SUPPLIES", MERGE_SUPPLIES, "products"),
        ("IN_CATEGORY", MERGE_IN_CATEGORY, "products"),
        ("LOCATED_IN", MERGE_LOCATED_IN, "suppliers"),
        ("DELIVERS_TO", MERGE_DELIVERS_TO, "supplier_delivery"),
        ("HOLDS", MERGE_HOLDS, "supplier_certifications"),
        ("PriceTier nodes + HAS_TIER", MERGE_PRICE_TIERS, "price_tiers"),
    ]
    for label, cypher, key in steps:
        rows = data[key]
        result = db.run_query(cypher, {"rows": rows})
        # Relationship steps end in RETURN count(*): the number of rows whose MATCH found
        # both ends. If it is lower than the row count, rows were silently skipped.
        if result and result[0]["matched"] != len(rows):
            raise RuntimeError(
                f"{label}: only {result[0]['matched']} of {len(rows)} rows matched their nodes"
            )
        print(f"  merged {label:<28} from {len(rows):>3} rows")


def main() -> int:
    """Dry run by default; with --write, load the graph. Return the process exit code."""
    parser = argparse.ArgumentParser(description="Load the sample data into Neo4j.")
    parser.add_argument("--write", action="store_true",
                        help="actually write to Neo4j (without it, nothing is written)")
    args = parser.parse_args()

    data = load_data()
    problems = validate(data)
    if problems:
        print("Data check FAILED. Nothing was written:")
        for problem in problems[:20]:
            print(f"  - {problem}")
        return 1
    want_nodes, want_rels = expected_counts(data)

    mode = "WRITE" if args.write else "DRY RUN (nothing is written; add --write to load)"
    print(f"Mode: {mode}")
    print("Data check passed: all references between the CSV files resolve, keys are unique.")

    try:
        before_nodes, before_rels = current_counts()
        print_table("Nodes", NODE_LABELS, {"in Neo4j now": before_nodes, "expected": want_nodes})
        print_table("Relationships", REL_TYPES,
                    {"in Neo4j now": before_rels, "expected": want_rels})

        if not args.write:
            print("\nDry run finished. Constraints, nodes and relationships above would be "
                  "created with MERGE; nothing was changed.")
            return 0

        print()
        write_all(data)
        after_nodes, after_rels = current_counts()
        print_table("Nodes", NODE_LABELS, {"before": before_nodes, "after": after_nodes,
                                           "added": {n: after_nodes.get(n, 0) - before_nodes.get(n, 0)
                                                     for n in NODE_LABELS}})
        print_table("Relationships", REL_TYPES, {
            "before": before_rels, "after": after_rels,
            "added": {t: after_rels.get(t, 0) - before_rels.get(t, 0) for t in REL_TYPES}})

        matches = (all(after_nodes.get(n, 0) == want_nodes[n] for n in NODE_LABELS)
                   and all(after_rels.get(t, 0) == want_rels[t] for t in REL_TYPES))
        print("\nCounts match the expected numbers." if matches
              else "\nWARNING: counts do NOT match the expected numbers.")
        return 0 if matches else 1
    except Exception as error:  # report any failure as text, never a stack trace
        print(f"Neo4j step FAILED: {type(error).__name__}: {redact(str(error))}")
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
