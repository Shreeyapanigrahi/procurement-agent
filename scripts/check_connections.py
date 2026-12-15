"""Connection test: one Cypher query to Neo4j and one embedding request to Gemini.

Run from the repo root:  python scripts/check_connections.py
Uses 1 Gemini request in total. Prints no secret values.
"""

import os
import sys
from pathlib import Path

# Allow `import procurement_agent` when this file is run as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from procurement_agent import db  # noqa: E402


def redact(message: str) -> str:
    """Replace any configuration value found in an error message with its variable name."""
    for name in db.ENV_VARIABLE_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            message = message.replace(value, f"<{name}>")
    return message


def check_neo4j() -> bool:
    """Run one read-only Cypher query and print the result. Return True on success."""
    try:
        rows = db.run_query("MATCH (n) RETURN count(n) AS node_count")
        print(f"Neo4j OK: query returned {rows}")
        return True
    except Exception as error:  # report any failure as text, never a stack trace
        print(f"Neo4j FAILED: {type(error).__name__}: {redact(str(error))}")
        return False
    finally:
        db.close()


def check_embedding() -> bool:
    """Embed one test sentence and print the vector length. Return True on success."""
    try:
        vector = db.embed_text("Which supplier offers the best price for A4 paper?")
        print(f"Gemini embedding OK: vector length = {len(vector)}")
        return True
    except Exception as error:
        print(f"Gemini embedding FAILED: {type(error).__name__}: {redact(str(error))}")
        return False


def main() -> int:
    """Run both checks (one Gemini request) and return the process exit code."""
    neo4j_ok = check_neo4j()
    embedding_ok = check_embedding()
    return 0 if (neo4j_ok and embedding_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
