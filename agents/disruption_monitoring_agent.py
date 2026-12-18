"""Agent 1: reads a news article and records the disruption it reports (config/tasks.yaml, analyze_disruptions_task)."""

from crewai import Agent


class DisruptionMonitoringAgent(Agent):
    """Extracts whether a disruption is ongoing, its type and scope, and the countries, industries and companies it
    affects. The agent has no tools: the article is part of its task prompt."""
