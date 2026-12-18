"""The multi-agent pipeline of Chapter 4, built on CrewAI. The agents and their prompts are defined in config/."""

import os
from pathlib import Path

import yaml
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from agents.chief_supply_chain_agent import ChiefSupplyChainAgent
from tools.crewai_tool_wrapper import wrap_tool
from tools.entity_resolver_tool import resolve_entity_struct
from tools.tier_calculator_tool import calculate_tier_struct
from tools.openai_search_tool import openai_search_tool


CONFIG = Path(__file__).resolve().parent / "config"


def load_yaml_config(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def load_company_config():
    """The monitored company used when none is given."""
    return load_yaml_config("company_config.yaml")["company"]


@CrewBase
class SupplyChainCrew:
    def __init__(self, company_name: str = None):
        self.company_name = company_name or load_company_config()["name"]
        self.agents_config = load_yaml_config("agents.yaml")
        self.tasks_config = load_yaml_config("tasks.yaml")

        self._format_configs()

    def _format_configs(self):
        """Insert the monitored company in the prompts. The other placeholders are filled by CrewAI at run time."""
        for configs, keys in ((self.agents_config, ("role", "goal", "backstory")),
                              (self.tasks_config, ("description", "expected_output"))):
            for config in configs.values():
                for key in keys:
                    config[key] = config[key].replace("{company_name}", self.company_name)

    @agent
    def disruption_monitoring_agent(self) -> Agent:
        from agents.disruption_monitoring_agent import DisruptionMonitoringAgent
        return DisruptionMonitoringAgent(
            config=self.agents_config["disruption_monitoring_agent"],
            tools=[],
            verbose=True
        )

    @agent
    def kg_query_agent(self) -> Agent:
        from agents.kg_query_agent import KGQueryAgent
        from tools.kg_orchestration_tools import build_and_save_kg_tool
        return KGQueryAgent(
            config=self.agents_config["kg_query_agent"],
            tools=[wrap_tool(build_and_save_kg_tool)],
            verbose=True
        )

    @agent
    def product_search_agent(self) -> Agent:
        from agents.product_search_agent import ProductSearchAgent
        return ProductSearchAgent(
            config=self.agents_config["product_search_agent"],
            tools=[
                wrap_tool(openai_search_tool),
                wrap_tool(calculate_tier_struct),
                wrap_tool(resolve_entity_struct)
            ],
            verbose=True
        )

    @agent
    def risk_manager_agent(self) -> Agent:
        """Calls the risk tool with the scenario identifier; the tool reads the disrupted paths from disk and its
        result is the agent's answer."""
        from tools.tier1_comprehensive_risk_tool import tier1_comprehensive_risk_tool
        return Agent(
            config=self.agents_config["risk_manager_agent"],
            tools=[wrap_tool(tier1_comprehensive_risk_tool)],
            verbose=True
        )

    @agent
    def chief_supply_chain_agent(self) -> Agent:
        return ChiefSupplyChainAgent(
            config=self.agents_config["chief_supply_chain_agent"],
            tools=[],
            verbose=True
        )

    @agent
    def sourcing_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["sourcing_agent"],
            tools=[wrap_tool(openai_search_tool)],
            verbose=True
        )

    @task
    def analyze_disruptions_task(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_disruptions_task"],
            agent=self.disruption_monitoring_agent()
        )

    @task
    def kg_query_task(self) -> Task:
        return Task(
            config=self.tasks_config["kg_query_task"],
            agent=self.kg_query_agent()
        )

    @task
    def product_search_task(self) -> Task:
        return Task(
            config=self.tasks_config["product_search_task"],
            agent=self.product_search_agent()
        )

    @task
    def risk_manager_task(self) -> Task:
        return Task(
            config=self.tasks_config["risk_manager_task"],
            agent=self.risk_manager_agent()
        )

    @task
    def decision_making_task(self) -> Task:
        return Task(
            config=self.tasks_config["decision_making_task"],
            agent=self.chief_supply_chain_agent()
        )

    @task
    def sourcing_task(self) -> Task:
        return Task(
            config=self.tasks_config["sourcing_task"],
            agent=self.sourcing_agent()
        )

    @crew
    def crew(self) -> Crew:
        """The crew. With DISABLE_PRODUCT_AGENTS=1 only the four evaluated agents run: Disruption Monitor, Knowledge
        Graph Query, Risk Manager and CSCO."""
        disable_product_agents = os.environ.get("DISABLE_PRODUCT_AGENTS", "0") == "1"

        if disable_product_agents:
            agents_list = [
                self.disruption_monitoring_agent(),
                self.kg_query_agent(),
                self.risk_manager_agent(),
                self.chief_supply_chain_agent()
            ]
            tasks_list = [
                self.analyze_disruptions_task(),
                self.kg_query_task(),
                self.risk_manager_task(),
                self.decision_making_task()
            ]
        else:
            agents_list = [
                self.disruption_monitoring_agent(),
                self.kg_query_agent(),
                self.product_search_agent(),
                self.risk_manager_agent(),
                self.chief_supply_chain_agent(),
                self.sourcing_agent()
            ]
            tasks_list = [
                self.analyze_disruptions_task(),
                self.kg_query_task(),
                self.product_search_task(),
                self.risk_manager_task(),
                self.decision_making_task(),
                self.sourcing_task()
            ]

        return Crew(
            agents=agents_list,
            tasks=tasks_list,
            process=Process.sequential,
            verbose=True,
            full_output=True,
            planning=False
        )
