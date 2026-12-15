"""Named, parameterised read-only Cypher queries (CLAUDE.md: all Cypher lives here).

Values always travel in parameters (`$name`), never inside the query text.
Step 4 adds only the two document-search queries; Step 5 adds the rest.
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
