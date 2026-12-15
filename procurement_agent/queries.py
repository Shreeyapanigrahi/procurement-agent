"""Named, parameterised read-only Cypher queries (CLAUDE.md: all Cypher lives here).

Values always travel in parameters (`$name`), never inside the query text.
Step 4 added the two document-search queries; Step 5 added the graph queries below them.
"""

# Name of the vector index on DocChunk.embedding (created by data/load_graph.py).
VECTOR_INDEX_NAME = "doc_chunk_embedding"

# Search ALL policy chunks. The vector index returns the $top_k chunks closest to the
# question's embedding; we then look up which supplier each chunk belongs to.
# Returns: supplier, source (file name), text, score (cosine similarity, higher = closer).
SEARCH_CHUNKS = """
CALL db.index.vector.queryNodes($index_name, $top_k, $embedding) YIELD node, score
MATCH (s:Supplier)-[:HAS_DOC]->(node)
RETURN s.name AS supplier, node.source AS source, node.text AS text, score
ORDER BY score DESC
"""

# Graph-filtered search (the GraphRAG step): start from ONE supplier, follow HAS_DOC to
# only its chunks, and rank those by exact cosine similarity. Filtering first means the
# supplier's chunks cannot be crowded out of a global top-k list by other suppliers.
# Returns the same columns as SEARCH_CHUNKS.
SEARCH_CHUNKS_FOR_SUPPLIER = """
MATCH (s:Supplier {name: $supplier})-[:HAS_DOC]->(c:DocChunk)
WITH s, c, vector.similarity.cosine(c.embedding, $embedding) AS score
RETURN s.name AS supplier, c.source AS source, c.text AS text, score
ORDER BY score DESC
LIMIT $top_k
"""

# ---------------------------------------------------------------------------------------
# Step 5: graph queries used by the tools (all read-only; every value is a parameter).
# Name matching is case-insensitive (toLower on both sides) because the model may change case.
# ---------------------------------------------------------------------------------------

# Used by find_suppliers. One row per (supplier, product) that passes every filter.
# A filter whose parameter is null is switched off ("$x IS NULL OR ...").
# Parameters: category, product_keyword, located_in_city, delivers_to_city, certification,
#   max_lead_days, max_unit_price, quantity (all may be null).
# Price used for filtering and sorting = the tier price for $quantity (highest tier whose
# minQty <= quantity); the list price if no quantity is given or no tier applies.
# The fixed ORDER BY (price, supplier, product, sku) makes results repeatable.
#   $keyword_words is the product keyword split into lower-case words (null if no keyword):
#   every word must appear in the product name, in any order, so "3-ply corrugated box"
#   finds "Corrugated Box 3-Ply 12x10x8 in" (changed in Step 8 after evaluation run 1).
FIND_SUPPLIERS = """
MATCH (s:Supplier)-[:SUPPLIES]->(p:Product)-[:IN_CATEGORY]->(c:Category)
WHERE ($category IS NULL OR toLower(c.name) = toLower($category))
  AND ($keyword_words IS NULL OR all(w IN $keyword_words WHERE toLower(p.name) CONTAINS w))
  AND ($located_in_city IS NULL
       OR EXISTS { (s)-[:LOCATED_IN]->(h:City) WHERE toLower(h.name) = toLower($located_in_city) })
  AND ($certification IS NULL
       OR EXISTS { (s)-[:HOLDS]->(k:Certification) WHERE toLower(k.name) = toLower($certification) })
OPTIONAL MATCH (s)-[d:DELIVERS_TO]->(dc:City)
  WHERE $delivers_to_city IS NOT NULL AND toLower(dc.name) = toLower($delivers_to_city)
WITH s, p, c, d
WHERE ($delivers_to_city IS NULL OR d IS NOT NULL)
  AND ($max_lead_days IS NULL OR d.leadDays <= $max_lead_days)
OPTIONAL MATCH (p)-[:HAS_TIER]->(t:PriceTier)
WITH s, p, c, d, t ORDER BY t.minQty
WITH s, p, c, d, collect(CASE WHEN t IS NULL THEN null ELSE {min_qty: t.minQty, unit_price: t.unitPrice} END) AS tiers
WITH s, p, c, d, tiers,
     [x IN tiers WHERE $quantity IS NOT NULL AND x.min_qty <= $quantity | x.unit_price] AS applicable
WITH s, p, c, d, tiers, coalesce(last(applicable), p.unitPrice) AS price
WHERE $max_unit_price IS NULL OR price <= $max_unit_price
RETURN s.name AS supplier, s.rating AS rating, p.sku AS sku, p.name AS product,
       c.name AS category, p.unitPrice AS list_price, tiers,
       price AS unit_price_at_quantity, p.minOrderQty AS min_order_qty,
       d.leadDays AS lead_days
ORDER BY price, supplier, product, sku
"""

# Valid values for the filters, used to explain an empty result ("Chennai is not a city here").
LIST_FILTER_VALUES = """
CALL () { MATCH (c:Category) RETURN collect(c.name) AS categories }
CALL () { MATCH (c:City) RETURN collect(c.name) AS cities }
CALL () { MATCH (k:Certification) RETURN collect(k.name) AS certifications }
RETURN categories, cities, certifications
"""

# Used only when find_suppliers found nothing: does ANY product match the keyword words
# (and category, if given), ignoring every other filter? Tells "the keyword matches no
# product" apart from "products exist but the other filters exclude them".
COUNT_PRODUCTS_FOR_KEYWORD = """
MATCH (p:Product)-[:IN_CATEGORY]->(c:Category)
WHERE ($category IS NULL OR toLower(c.name) = toLower($category))
  AND all(w IN $keyword_words WHERE toLower(p.name) CONTAINS w)
RETURN count(p) AS products
"""

LIST_SUPPLIER_NAMES = """
MATCH (s:Supplier) RETURN s.name AS name ORDER BY name
"""

# Used by get_supplier_profile. Pattern comprehensions collect each list in one round trip.
GET_SUPPLIER_PROFILE = """
MATCH (s:Supplier) WHERE toLower(s.name) = toLower($supplier_name)
RETURN s.name AS name, s.rating AS rating, s.foundedYear AS founded_year,
  [(s)-[:LOCATED_IN]->(h:City) | h.name] AS located_in,
  [(s)-[:HOLDS]->(k:Certification) | k.name] AS certifications,
  [(s)-[d:DELIVERS_TO]->(dc:City) | {city: dc.name, lead_days: d.leadDays}] AS delivers_to,
  [(s)-[:SUPPLIES]->(p:Product) | {
      sku: p.sku, name: p.name, list_price: p.unitPrice, min_order_qty: p.minOrderQty,
      category: head([(p)-[:IN_CATEGORY]->(c:Category) | c.name]),
      tiers: [(p)-[:HAS_TIER]->(t:PriceTier) | {min_qty: t.minQty, unit_price: t.unitPrice}]
  }] AS products
"""

# Used by calculate_bulk_price and draft_purchase_order: one product by SKU with its supplier
# and price tiers. The tier list is sorted in Python.
GET_PRODUCT_PRICING = """
MATCH (s:Supplier)-[:SUPPLIES]->(p:Product {sku: $sku})
RETURN p.sku AS sku, p.name AS product, s.name AS supplier,
       p.unitPrice AS list_price, p.minOrderQty AS min_order_qty,
       [(p)-[:HAS_TIER]->(t:PriceTier) | {min_qty: t.minQty, unit_price: t.unitPrice}] AS tiers
"""

# Used by draft_purchase_order: the cities a supplier delivers to, with lead times.
GET_SUPPLIER_DELIVERY = """
MATCH (s:Supplier {name: $supplier})-[d:DELIVERS_TO]->(c:City)
RETURN c.name AS city, d.leadDays AS lead_days
ORDER BY city
"""

# Used by search_documents when the model names suppliers: the same graph-filtered search as
# SEARCH_CHUNKS_FOR_SUPPLIER, but for a list of suppliers, best chunks overall first.
SEARCH_CHUNKS_FOR_SUPPLIERS = """
MATCH (s:Supplier)-[:HAS_DOC]->(c:DocChunk)
WHERE s.name IN $suppliers
WITH s, c, vector.similarity.cosine(c.embedding, $embedding) AS score
RETURN s.name AS supplier, c.source AS source, c.text AS text, score
ORDER BY score DESC, supplier, source
LIMIT $top_k
"""
