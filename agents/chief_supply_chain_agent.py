"""Agent 6: decides an action for every exposed Tier-1 supplier (config/tasks.yaml, decision_making_task)."""

import json
import re

from crewai import Agent


class ChiefSupplyChainAgent(Agent):
    """Applies the decision rule to the risk scores of all exposed suppliers and justifies each listed decision. The
    agent has no tools: the risk assessment is the context of its task."""

    def execute_task(self, task, context=None, tools=None):
        """Run the task and return its answer as a JSON string; an answer that is not JSON is returned as it is."""
        answer = super().execute_task(task, context, tools)
        answer = getattr(answer, "raw", answer)
        if isinstance(answer, dict):
            return json.dumps(answer, indent=2, default=str)
        if not isinstance(answer, str):
            return str(answer) if answer else ""
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", answer, re.DOTALL)
        for candidate in (answer, fenced.group(1) if fenced else None):
            try:
                return json.dumps(json.loads(candidate), indent=2, default=str)
            except (TypeError, ValueError):
                continue
        return answer
