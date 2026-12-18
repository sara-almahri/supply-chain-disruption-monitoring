"""Agent 3: looks up the products exchanged along the disrupted paths (config/tasks.yaml, product_search_task)."""

from crewai import Agent


class ProductSearchAgent(Agent):
    """Uses the tools openai_search, resolve-entity and calculate-tier. It runs in the case study only; no path, score
    or action uses its output."""
