"""Connections to Neo4j and the Gemini embedding API.

Everything is configured from environment variables only. Locally they are loaded from
`.env` by python-dotenv; when deployed they come from Streamlit secrets: at server start,
Streamlit copies every top-level secret into `os.environ` before the page runs (checked in
the installed streamlit 1.68.0, `web/bootstrap.py` and `runtime/secrets.py`).
"""

import os
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from neo4j import Driver, GraphDatabase

# Read `.env` (if present) into os.environ. Real environment variables take priority.
load_dotenv()

# Names of every variable this project needs (values are never stored in code).
ENV_VARIABLE_NAMES = (
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_EMBED_MODEL",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
)

DB_RETRY_SECONDS = 4.0
DB_CONNECT_TIMEOUT_SECONDS = 10.0

_driver: Optional[Driver] = None
_genai_client: Optional[genai.Client] = None


def get_env(name: str) -> str:
    """Return the value of an environment variable, or raise if it is missing or empty.

    The error message names the variable but never shows any value.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set. Add it to .env (local) "
                           "or to the app's Secrets (Streamlit Community Cloud).")
    return value


def get_driver() -> Driver:
    """Return a shared Neo4j driver (created on first use).

    A driver manages a pool of connections, so one is created and reused.
    """
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            get_env("NEO4J_URI"),
            auth=(get_env("NEO4J_USERNAME"), get_env("NEO4J_PASSWORD")),
            # Fail fast when the database is unreachable (for example a paused Aura Free
            # instance). The default is to retry for 30 s per query, which leaves a chat
            # user waiting for minutes.
            max_transaction_retry_time=DB_RETRY_SECONDS,
            connection_timeout=DB_CONNECT_TIMEOUT_SECONDS,
        )
    return _driver


def run_query(cypher: str, parameters: Optional[dict] = None) -> list[dict]:
    """Run one parameterised Cypher query and return the rows as a list of dicts."""
    records, _, _ = get_driver().execute_query(cypher, parameters or {})
    return [record.data() for record in records]


def get_genai_client() -> genai.Client:
    """Return a shared Gemini client (created on first use)."""
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(api_key=get_env("GOOGLE_API_KEY"))
    return _genai_client


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Embed several texts in ONE Gemini request and return one vector per text.

    Args:
        texts: The texts to embed. Counts as one request however many texts it holds
            (whether the free-tier limit counts each text is not verified yet).
        task_type: "RETRIEVAL_DOCUMENT" for text stored in the index,
            "RETRIEVAL_QUERY" for a user's search question.
    """
    response = get_genai_client().models.embed_content(
        model=get_env("GEMINI_EMBED_MODEL"),
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [embedding.values for embedding in response.embeddings]


def embed_text(text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
    """Embed one text and return its vector (a list of floats)."""
    return embed_texts([text], task_type=task_type)[0]


def close() -> None:
    """Close the shared Neo4j driver, if one was opened."""
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None
