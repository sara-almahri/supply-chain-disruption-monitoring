"""
Connection to the supply network in Neo4j, made when it is first used.

    from tools.neo4j_setup import graph           # langchain_community Neo4jGraph
    from tools.neo4j_setup import neo4j_vector    # vector search over the company embeddings

The credentials are read from the environment or from .env (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE
and OPENAI_API_KEY). A name is None when the credentials are missing or the database cannot be reached.
"""

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector
from neo4j import GraphDatabase

load_dotenv()

NEO4J_URI = os.environ.get("NEO4J_URI", "")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

logger = logging.getLogger(__name__)

_graph: Optional[Neo4jGraph] = None
_neo4j_vector: Optional[Neo4jVector] = None


def validate_connection() -> bool:
    """Check that the database answers a query with the configured credentials."""
    if not (NEO4J_URI and NEO4J_PASSWORD):
        logger.error("NEO4J_URI and NEO4J_PASSWORD must be set (.env.example)")
        return False
    try:
        with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD)) as driver:
            with driver.session(database=NEO4J_DATABASE) as session:
                session.run("RETURN 1 AS test").consume()
        return True
    except Exception as exc:
        logger.error("Neo4j connection failed: %s", exc)
        return False


def _connect_graph() -> Optional[Neo4jGraph]:
    global _graph
    if _graph is None and validate_connection():
        _graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, database=NEO4J_DATABASE,
                            refresh_schema=False)
    return _graph


def _connect_vector() -> Optional[Neo4jVector]:
    global _neo4j_vector
    if _neo4j_vector is None:
        if not OPENAI_API_KEY:
            logger.error("OPENAI_API_KEY must be set (.env.example)")
            return None
        if _connect_graph() is None:
            return None
        _neo4j_vector = Neo4jVector.from_existing_graph(
            url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD, database=NEO4J_DATABASE,
            embedding=OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY),
            index_name="company_unstructured_idx",
            node_label="Company",
            text_node_properties=["unstructured_data"],
            embedding_node_property="embedding",
        )
    return _neo4j_vector


def __getattr__(name: str):
    if name == "graph":
        return _connect_graph()
    if name == "neo4j_vector":
        return _connect_vector()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
