#!/usr/bin/env python3
"""Embeddings of every company in Neo4j (text-embedding-3-small) and their vector index.

    python scripts/generate_company_embeddings.py

They are used by the name look-up of the Product Search Agent (tools/entity_resolver_tool.py) in the case study. The path
tool resolves names by fixed rules (offline/names.py) and does not use them. Run once after scripts/load_network.py.
Needs an OpenAI API key and Neo4j 5.11 or later.
"""

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from tools.neo4j_setup import graph  # noqa: E402

MODEL = "text-embedding-3-small"
BATCH = 100

COMPANIES = """
MATCH (c:Company)
OPTIONAL MATCH (c)-[:locatedIn]->(country:Country)
RETURN c.name AS name, c.industry AS industry, collect(DISTINCT country.name) AS countries
ORDER BY c.name
"""
STORE = """
UNWIND $batch AS item
MATCH (c:Company {name: item.name})
SET c.embedding_text = item.text, c.embedding = item.embedding, c.embedding_model = item.model
"""
INDEX = """
CREATE VECTOR INDEX company_embedding_index IF NOT EXISTS
FOR (c:Company) ON c.embedding
OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}
"""

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def description(company):
    """Name, industry and country of a company as one text."""
    parts = [f"Company: {company['name']}"]
    if company["industry"]:
        parts.append(f"Industry: {company['industry']}")
    countries = ", ".join(c for c in company["countries"] if c)
    if countries:
        parts.append(f"Located in: {countries}")
    return " | ".join(parts)


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env (see .env.example).")
    if graph is None:
        raise SystemExit("Neo4j cannot be reached; check the credentials in .env.")
    client = OpenAI(timeout=60, max_retries=5)
    companies = graph.query(COMPANIES)
    for i in range(0, len(companies), BATCH):
        batch = companies[i:i + BATCH]
        texts = [description(c) for c in batch]
        vectors = client.embeddings.create(input=texts, model=MODEL).data
        graph.query(STORE, {"batch": [{"name": c["name"], "text": t, "embedding": v.embedding, "model": MODEL}
                                      for c, t, v in zip(batch, texts, vectors)]})
        logger.info("%s of %s companies embedded", i + len(batch), len(companies))
    graph.query(INDEX)
    logger.info("Vector index company_embedding_index is ready")


if __name__ == "__main__":
    main()
