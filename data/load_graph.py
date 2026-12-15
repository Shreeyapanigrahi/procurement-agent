"""Load the sample data from data/output/ into Neo4j (SPEC 5.2 to 5.4).

Run from the repo root:
    python data/load_graph.py            # DRY RUN: shows the plan, writes nothing, no API calls
    python data/load_graph.py --write    # constraints, nodes, relationships, doc chunks, index

Safe to run twice: every write uses MERGE, so a second run adds nothing.
This script never deletes anything. Only `--write` calls the Gemini embedding API, and
embeddings are cached on disk, so a re-run costs 0 requests.
This is the ONLY file that writes to Neo4j; agent tools are read-only.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from google.genai import errors as genai_errors

# Allow `import procurement_agent` when this file is run as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from procurement_agent import db  # noqa: E402
from procurement_agent.queries import VECTOR_INDEX_NAME  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
POLICY_DIR = OUTPUT_DIR / "policies"
EMBEDDING_CACHE_PATH = OUTPUT_DIR / "embedding_cache.json"  # git-ignored with data/output/

# Chunking and embedding settings (rate-limit plan in docs/PROGRESS.md).
CHUNK_CHARS = 500  # "about 500 characters" (SPEC 5.4); sections are never cut in half
EMBED_DIMENSION = 3072  # output size of gemini-embedding-001; the vector index must match
EMBED_TASK_TYPE = "RETRIEVAL_DOCUMENT"  # for text stored in the index (queries use RETRIEVAL_QUERY)
EMBED_BATCH_SIZE = 20  # chunks per embedding request
EMBED_PAUSE_SECONDS = 3  # pause between two embedding requests
RETRY_WAITS_SECONDS = (10, 20, 40)  # waits after a 429 error, then stop (no endless loop)
WRITE_BATCH_SIZE = 30  # chunks per Neo4j write (each carries a 3072-number vector)
TITLE_SEPARATOR = " - Supplier Policy Document"  # first line: "<Supplier> - Supplier Policy ..."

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
    # Not in SPEC 5.4 (agreed with the user at Step 4): lets MERGE find a chunk by its id.
    "CREATE CONSTRAINT docchunk_id_unique IF NOT EXISTS "
    "FOR (n:DocChunk) REQUIRE n.chunkId IS UNIQUE",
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

# One DocChunk per chunkId (file name + number). SET stores the text and its embedding
# (a list of 3072 numbers); MERGE on HAS_DOC links the chunk to its supplier.
MERGE_DOC_CHUNKS = (
    "UNWIND $rows AS row "
    "MATCH (s:Supplier {name: row.supplier}) "
    "MERGE (c:DocChunk {chunkId: row.chunkId}) "
    "SET c.text = row.text, c.source = row.source, c.embedding = row.embedding "
    "MERGE (s)-[:HAS_DOC]->(c) RETURN count(*) AS matched"
)

# Neo4j does not accept parameters for the dimension or options, so they are fixed text.
# The name must equal procurement_agent.queries.VECTOR_INDEX_NAME and the dimension must
# equal EMBED_DIMENSION; `create_vector_index` checks both after creating it.
CREATE_VECTOR_INDEX = (
    "CREATE VECTOR INDEX doc_chunk_embedding IF NOT EXISTS "
    "FOR (c:DocChunk) ON (c.embedding) "
    "OPTIONS {indexConfig: {`vector.dimensions`: 3072, `vector.similarity_function`: 'cosine'}}"
)

# Read-only: the state of one index (ONLINE and 100 percent populated means usable).
SHOW_INDEX = (
    "SHOW INDEXES YIELD name, type, state, populationPercent, options "
    "WHERE name = $name RETURN type, state, populationPercent, options"
)

# Read-only count queries (used by the dry run and for the before/after comparison).
COUNT_NODES = "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS total"
COUNT_RELATIONSHIPS = "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS total"

# What each write step is called, which Cypher it runs, and which CSV rows it uses.
# Order matters: nodes first, then the relationships that connect them.
NODE_LABELS = ["Supplier", "Product", "Category", "City", "Certification", "PriceTier",
               "DocChunk"]
REL_TYPES = ["SUPPLIES", "IN_CATEGORY", "LOCATED_IN", "DELIVERS_TO", "HOLDS", "HAS_TIER",
             "HAS_DOC"]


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
    data["chunks"] = build_chunks()
    return data


# ---------------------------------------------------------------------------
# Policy documents -> chunks (SPEC 5.4 step 4)
# ---------------------------------------------------------------------------


def split_document(text: str) -> list[str]:
    """Split one policy document into chunks of up to about CHUNK_CHARS characters.

    The documents are made of short sections separated by a blank line. Sections are packed
    together until adding the next one would pass CHUNK_CHARS; a section is never cut in
    half, so a chunk is always whole sentences about one or two topics. (A single section
    longer than CHUNK_CHARS would stay whole; none of the sample documents has one.)
    """
    sections = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for section in sections:
        joined = f"{current}\n\n{section}" if current else section
        if current and len(joined) > CHUNK_CHARS:
            chunks.append(current)
            current = section
        else:
            current = joined
    if current:
        chunks.append(current)
    return chunks


def build_chunks() -> list[dict]:
    """Read every file in data/output/policies/ and return one dict per chunk.

    Each dict has: chunkId ("<file name>#<number>", stable between runs), supplier (taken from
    the first line of the document), source (the file name) and text.
    """
    if not POLICY_DIR.exists():
        raise FileNotFoundError(f"{POLICY_DIR} not found. Run `python data/generate.py` first.")
    chunks: list[dict] = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        first_line = text.strip().splitlines()[0]
        supplier = first_line.split(TITLE_SEPARATOR)[0] if TITLE_SEPARATOR in first_line else ""
        for number, chunk_text in enumerate(split_document(text), start=1):
            chunks.append({"chunkId": f"{path.name}#{number}", "supplier": supplier,
                           "source": path.name, "text": chunk_text})
    return chunks


# ---------------------------------------------------------------------------
# Embeddings: disk cache, batches, pauses, limited retries
# ---------------------------------------------------------------------------


def cache_key(text: str) -> str:
    """Return the cache key for a chunk: a hash of model name + task type + text.

    Changing the model, the task type or one character of the text gives a new key, so
    a stale vector is never reused.
    """
    raw = f"{db.get_env('GEMINI_EMBED_MODEL')}\n{EMBED_TASK_TYPE}\n{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_cache() -> dict[str, list[float]]:
    """Return the saved embeddings ({key: vector}); an empty dict if there is no cache yet."""
    if not EMBEDDING_CACHE_PATH.exists():
        return {}
    return json.loads(EMBEDDING_CACHE_PATH.read_text(encoding="utf-8"))


def save_cache(cache: dict[str, list[float]]) -> None:
    """Save the cache. Written to a temp file first so an interruption cannot corrupt it."""
    temp_path = EMBEDDING_CACHE_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(cache), encoding="utf-8")
    os.replace(temp_path, EMBEDDING_CACHE_PATH)


def chunks_to_embed(chunks: list[dict], cache: dict[str, list[float]]) -> list[dict]:
    """Return the chunks whose embedding is not in the cache yet."""
    return [chunk for chunk in chunks if cache_key(chunk["text"]) not in cache]


def embedding_requests_needed(missing_count: int) -> int:
    """Return how many embedding requests it takes to embed `missing_count` chunks."""
    return math.ceil(missing_count / EMBED_BATCH_SIZE)


def embed_batch_with_retry(texts: list[str]) -> tuple[list[list[float]], int]:
    """Embed one batch of texts. On a 429 (rate limit) error wait and retry a few times.

    Waits RETRY_WAITS_SECONDS (10, 20, 40 s) between attempts, then stops with an error:
    there is no endless loop. Any other error is raised straight away.
    Returns (vectors, number of requests sent, retries included).
    """
    requests_sent = 0
    for wait in (*RETRY_WAITS_SECONDS, None):
        requests_sent += 1
        try:
            vectors = db.embed_texts(texts, task_type=EMBED_TASK_TYPE)
            return vectors, requests_sent
        except genai_errors.ClientError as error:
            if error.code != 429:
                raise
            if wait is None:
                raise RuntimeError(
                    "Gemini rate limit (429) still failing after waits of "
                    f"{', '.join(str(w) for w in RETRY_WAITS_SECONDS)} s. Stopping. Embeddings "
                    "already saved are kept in the cache, so run again later to continue."
                ) from error
            print(f"  429 rate limit: waiting {wait} s, then retrying")
            time.sleep(wait)
    raise AssertionError("unreachable")  # the loop above always returns or raises


def embed_missing(chunks: list[dict], cache: dict[str, list[float]]) -> int:
    """Embed every chunk not yet cached, in batches, saving the cache after each batch.

    The first batch doubles as the "small test" from the rate-limit plan: the number of
    vectors must equal the number of texts and each vector must have EMBED_DIMENSION
    numbers, otherwise we stop before spending more requests.
    Returns the number of Gemini requests sent.
    """
    missing = chunks_to_embed(chunks, cache)
    batches = [missing[i:i + EMBED_BATCH_SIZE] for i in range(0, len(missing), EMBED_BATCH_SIZE)]
    total_requests = 0
    for number, batch in enumerate(batches, start=1):
        if number > 1:
            time.sleep(EMBED_PAUSE_SECONDS)  # stay well under the free-tier limits
        vectors, sent = embed_batch_with_retry([chunk["text"] for chunk in batch])
        total_requests += sent
        if len(vectors) != len(batch):
            raise RuntimeError(f"Sent {len(batch)} texts but got {len(vectors)} vectors back.")
        wrong = {len(vector) for vector in vectors if len(vector) != EMBED_DIMENSION}
        if wrong:
            raise RuntimeError(f"Expected vectors of {EMBED_DIMENSION} numbers, got {wrong}.")
        for chunk, vector in zip(batch, vectors):
            cache[cache_key(chunk["text"])] = vector
        save_cache(cache)
        print(f"  embedded batch {number} of {len(batches)} ({len(batch)} chunks)")
    return total_requests


def create_vector_index() -> None:
    """Create the vector index if missing, wait until it is ONLINE, and check its settings."""
    db.run_query(CREATE_VECTOR_INDEX)
    for _ in range(30):  # up to about 60 s: the index fills in the background
        rows = db.run_query(SHOW_INDEX, {"name": VECTOR_INDEX_NAME})
        if not rows:
            raise RuntimeError(f"Index {VECTOR_INDEX_NAME} was not found after creating it.")
        if rows[0]["state"] == "ONLINE" and rows[0]["populationPercent"] == 100.0:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"Index {VECTOR_INDEX_NAME} is not ONLINE after 60 s. Check the Aura console.")
    config = rows[0]["options"]["indexConfig"]
    dimension = config["vector.dimensions"]
    if dimension != EMBED_DIMENSION:
        raise RuntimeError(f"Index dimension is {dimension}, expected {EMBED_DIMENSION}.")
    print(f"Vector index {VECTOR_INDEX_NAME}: ONLINE, dimension {dimension}, "
          f"{config['vector.similarity_function']} similarity")


def write_doc_chunks(chunks: list[dict]) -> int:
    """Embed the chunks (cached), MERGE them as DocChunk nodes with HAS_DOC, create the index.

    Returns the number of Gemini embedding requests sent (0 when everything is cached).
    """
    cache = read_cache()
    requests_sent = embed_missing(chunks, cache)
    rows = [{**chunk, "embedding": cache[cache_key(chunk["text"])]} for chunk in chunks]
    matched = 0
    for start in range(0, len(rows), WRITE_BATCH_SIZE):
        result = db.run_query(MERGE_DOC_CHUNKS, {"rows": rows[start:start + WRITE_BATCH_SIZE]})
        matched += result[0]["matched"] if result else 0
    if matched != len(rows):
        raise RuntimeError(f"DocChunk: only {matched} of {len(rows)} chunks matched a supplier")
    print(f"  merged {'DocChunk nodes + HAS_DOC':<28} from {len(rows):>3} rows")
    create_vector_index()
    return requests_sent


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

    # Every document must name a known supplier, and every supplier must have a document.
    check(data["chunks"], "supplier", suppliers, "policies/")
    for name in sorted(suppliers - {chunk["supplier"] for chunk in data["chunks"]}):
        problems.append(f"policies/: no document found for supplier {name!r}")
    chunk_ids = [chunk["chunkId"] for chunk in data["chunks"]]
    if len(chunk_ids) != len(set(chunk_ids)):
        problems.append("policies/: duplicate chunkId")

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
        "DocChunk": len(data["chunks"]),
    }
    rels = {
        "SUPPLIES": len(data["products"]),
        "IN_CATEGORY": len(data["products"]),
        "LOCATED_IN": len(data["suppliers"]),
        "DELIVERS_TO": len(data["supplier_delivery"]),
        "HOLDS": len(data["supplier_certifications"]),
        "HAS_TIER": len(data["price_tiers"]),
        "HAS_DOC": len(data["chunks"]),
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


def write_all(data: dict[str, list[dict]]) -> int:
    """Create the constraints, MERGE all nodes and relationships, then the document chunks.

    Returns the number of Gemini embedding requests sent (0 when all are cached).
    """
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
    return write_doc_chunks(data["chunks"])


def print_chunk_plan(chunks: list[dict]) -> None:
    """Print what Step 4 will do: chunk sizes, cache hits and the Gemini request count."""
    sizes = [len(chunk["text"]) for chunk in chunks]
    cache = read_cache()
    missing = chunks_to_embed(chunks, cache)
    print(f"\nDocument chunks: {len(chunks)} from {len({c['source'] for c in chunks})} "
          f"documents (length {min(sizes)} to {max(sizes)} characters, limit {CHUNK_CHARS})")
    print(f"Embedding cache: {len(chunks) - len(missing)} cached, {len(missing)} to embed")
    print(f"Gemini embedding requests --write would make: "
          f"{embedding_requests_needed(len(missing))} "
          f"({EMBED_BATCH_SIZE} chunks per request, {EMBED_PAUSE_SECONDS} s pause between)")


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
        print_chunk_plan(data["chunks"])
        before_nodes, before_rels = current_counts()
        print_table("Nodes", NODE_LABELS, {"in Neo4j now": before_nodes, "expected": want_nodes})
        print_table("Relationships", REL_TYPES,
                    {"in Neo4j now": before_rels, "expected": want_rels})

        if not args.write:
            index_rows = db.run_query(SHOW_INDEX, {"name": VECTOR_INDEX_NAME})
            print(f"\nVector index {VECTOR_INDEX_NAME}: "
                  f"{'exists (' + index_rows[0]['state'] + ')' if index_rows else 'not created yet'}")
            print("\nDry run finished. Constraints, nodes, relationships, chunks and the vector "
                  "index above would be created with MERGE; nothing was changed and no Gemini "
                  "request was made.")
            return 0

        print()
        requests_sent = write_all(data)
        print(f"Gemini embedding requests sent: {requests_sent}")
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
