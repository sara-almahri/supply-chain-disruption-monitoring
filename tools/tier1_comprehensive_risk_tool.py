"""
Risk tool of the Risk Manager Agent.

The agent passes the scenario identifier. The tool reads the disrupted paths and their metadata, which the path tool
(tools/kg_orchestration_tools.py) saved under that identifier, and returns the risk assessment of every exposed Tier-1
supplier (offline/risk_assessment.py, Equation 4.1). The assessment is also saved as JSON next to the paths.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from offline import risk_assessment
from tools.kg_orchestration_tools import TEMP_KG_DIR

logger = logging.getLogger(__name__)


class Tier1RiskCalculationInput(BaseModel):
    """Input schema for Tier-1 risk calculation.
    
    Only scenario_id is required. The tool loads all data from disk.
    """
    scenario_id: str = Field(
        ...,
        description="Scenario identifier (e.g., 'BMW_SC001'). "
                    "The tool loads KG data and disruption metadata from disk using this ID."
    )
    company_name: str = Field(
        default="",
        description="Monitored company name (e.g., 'Tesla'). "
                    "If not provided, will be derived from saved metadata."
    )


def _failed(message: str) -> Dict[str, Any]:
    logger.error(message)
    return {"error": message, "supplier_risk_scores": {}, "tier1_risk_profiles": [], "critical_suppliers": []}


def calculate_tier1_comprehensive_risks(scenario_id: str, company_name: str = "") -> Dict[str, Any]:
    """Risk assessment of every exposed Tier-1 supplier for the paths saved under scenario_id. The monitored company is
    the graph name recorded with the paths; company_name is used only if none is recorded."""
    meta_path = TEMP_KG_DIR / f"{scenario_id}_meta.json"
    if not meta_path.exists():
        return _failed(f"Meta file not found for scenario {scenario_id}. Expected at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    paths_file = Path(meta.get("kg_payload_path") or "")
    if not paths_file.is_file():
        return _failed(f"KG payload file not found: {paths_file}")
    paths = json.loads(paths_file.read_text(encoding="utf-8"))

    disruption = {
        "scope": meta.get("scope", "country"),
        "involved": {
            "countries": meta.get("disrupted_countries", []),
            "industries": meta.get("disrupted_industries", []),
            "companies": meta.get("disrupted_companies", []),
        },
    }
    try:
        assessment = risk_assessment.assess(meta.get("monitored_company") or company_name, paths, disruption)
    except Exception as exc:
        logger.exception("Risk calculation failed")
        return _failed(str(exc))

    target = TEMP_KG_DIR / f"{scenario_id}_risk.json"
    target.write_text(json.dumps(assessment, indent=2, default=str), encoding="utf-8")
    logger.info("Saved the risk scores of %s Tier-1 suppliers to %s", len(assessment["supplier_risk_scores"]), target)
    return assessment


tier1_comprehensive_risk_tool = StructuredTool(
    name="calculate_tier1_comprehensive_risks",
    description=(
        "Calculate comprehensive Tier-1 risk scores for all suppliers affected by a disruption. "
        "This tool loads all required data (KG results, disruption metadata) from disk using "
        "the scenario_id — you only need to pass the scenario_id string. "
        "The tool uses the SAME deterministic Python logic as ground truth generation: "
        "exposure depth, breadth, criticality, and centrality metrics are computed and "
        "aggregated to produce risk scores for ALL Tier-1 suppliers. "
        "Returns a complete risk assessment dict with supplier_risk_scores, "
        "tier1_risk_profiles, critical_suppliers, methodology, etc."
    ),
    func=calculate_tier1_comprehensive_risks,
    args_schema=Tier1RiskCalculationInput,
    return_direct=True,
)
