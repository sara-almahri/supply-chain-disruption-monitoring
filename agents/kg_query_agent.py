"""Agent 2: maps the reported disruption onto the supply network (config/tasks.yaml, kg_query_task)."""

from crewai import Agent


class KGQueryAgent(Agent):
    """Passes the disruption analysis to the path tool build_and_save_kg, which returns the disrupted supply paths of
    the monitored company, Tier 1 to Tier 4."""
