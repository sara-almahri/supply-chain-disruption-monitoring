#!/usr/bin/env python3
"""Load the supply network (dataset/supply_network.csv) into Neo4j.

    python scripts/load_network.py

Every node and relationship of the database named in .env is deleted first, so that it holds exactly the network: 6,222
companies and 96 countries, with 16,640 suppliesTo and 6,222 locatedIn relationships. The industry is a property of the
company. The script stops with an error if the loaded graph has another size.
"""

import csv
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent
NETWORK = ROOT / "dataset" / "supply_network.csv"
EXPECTED = {"companies": 6222, "countries": 96, "suppliesTo": 16640, "locatedIn": 6222}
BATCH = 1000

CONSTRAINTS = (
    "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (co:Country) REQUIRE co.name IS UNIQUE",
    "CREATE INDEX IF NOT EXISTS FOR (c:Company) ON (c.industry)",
)
LOAD = """
UNWIND $rows AS row
MERGE (s:Company {name: row.Supplier}) ON CREATE SET s.industry = row.`Supplier Industry`
MERGE (c:Company {name: row.Customer}) ON CREATE SET c.industry = row.`Customer Industry`
MERGE (sc:Country {name: row.`Supplier Country`})
MERGE (cc:Country {name: row.`Customer Country`})
MERGE (s)-[:suppliesTo]->(c)
MERGE (s)-[:locatedIn]->(sc)
MERGE (c)-[:locatedIn]->(cc)
"""
COUNTS = {
    "companies": "MATCH (n:Company) RETURN count(n) AS n",
    "countries": "MATCH (n:Country) RETURN count(n) AS n",
    "suppliesTo": "MATCH ()-[r:suppliesTo]->() RETURN count(r) AS n",
    "locatedIn": "MATCH ()-[r:locatedIn]->() RETURN count(r) AS n",
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def clear(session, batch=5000):
    """Delete every node and relationship, in batches."""
    while session.run("MATCH (n) WITH n LIMIT $k DETACH DELETE n RETURN count(*) AS n", k=batch).single()["n"]:
        pass


def main():
    load_dotenv(ROOT / ".env")
    uri, password = os.environ.get("NEO4J_URI"), os.environ.get("NEO4J_PASSWORD")
    if not uri or not password:
        raise SystemExit("Set NEO4J_URI and NEO4J_PASSWORD in .env (see .env.example).")
    with open(NETWORK, encoding="utf-8", newline="") as f:
        rows = [{k: v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    auth = (os.environ.get("NEO4J_USERNAME", "neo4j"), password)
    with GraphDatabase.driver(uri, auth=auth) as driver, \
            driver.session(database=os.environ.get("NEO4J_DATABASE", "neo4j")) as session:
        clear(session)
        for statement in CONSTRAINTS:
            session.run(statement).consume()
        for i in range(0, len(rows), BATCH):
            session.run(LOAD, rows=rows[i:i + BATCH]).consume()
            logger.info("%s of %s links loaded", min(i + BATCH, len(rows)), len(rows))
        counts = {name: session.run(query).single()["n"] for name, query in COUNTS.items()}
    logger.info("Graph: %s", counts)
    if counts != EXPECTED:
        raise SystemExit(f"The graph differs from the network: expected {EXPECTED}")


if __name__ == "__main__":
    main()
