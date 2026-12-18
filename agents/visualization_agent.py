"""Agent 4: draws the disrupted supply network (config/agents.yaml, visualization_agent). It calls no language model."""

import json
from typing import Any, Dict, List

from crewai import Agent

from tools.networkx_professional_visualization_tool import draw_disrupted_network


def _as_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def links_of(kg_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One link per adjacent pair of companies on the disrupted paths, labelled with the supplier's industry."""
    links = []
    for tier in ("tier_1", "tier_2", "tier_3", "tier_4"):
        for path in kg_results.get(tier) or []:
            for customer, supplier in zip(path, path[1:]):
                links.append({
                    "supplier_name": supplier.get("company", "Unknown"),
                    "supplier_country": supplier.get("country", "Unknown"),
                    "product": supplier.get("industry", "Unknown"),
                    "customer_name": customer.get("company", "Unknown"),
                    "customer_country": customer.get("country", "Unknown"),
                })
    return links


class VisualizationAgent(Agent):
    """Draws the monitored company, the disrupted companies and the companies between them by tier."""

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """inputs: kg_results (the disrupted paths), product_details (optional, with a chain_map of product links),
        disruption_analysis and company_name. Returns the address of the HTML page that holds the drawing."""
        kg_results = _as_dict(inputs.get("kg_results"))
        analysis = _as_dict(inputs.get("disruption_analysis"))
        links = _as_dict(inputs.get("product_details")).get("chain_map") or links_of(kg_results)
        if not links:
            return {"visualization_generated": False, "visualization_file_path": None,
                    "error": "there is no disrupted path to draw"}
        company = kg_results.get("monitored_company") or inputs.get("company_name")
        countries = kg_results.get("disrupted_countries") or (analysis.get("involved") or {}).get("countries") or []
        path = draw_disrupted_network(links, disrupted_countries=countries, main_company=company,
                                      disruption_type=analysis.get("type"))
        return {"visualization_generated": True, "visualization_file_path": path, "company_name": company}
