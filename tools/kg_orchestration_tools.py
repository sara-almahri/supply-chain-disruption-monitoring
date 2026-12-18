"""
Path tool of the Knowledge Graph Query Agent.

build_and_save_kg runs the path query (tools/full_supply_chain_path_tool.py), saves the disrupted paths to disk and
returns their metadata only, so that the paths, which can number thousands, do not pass through the language model.
The metadata is also saved under the scenario identifier, where the risk tool reads it.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from tools.full_supply_chain_path_tool import build_disrupted_supply_chains

logger = logging.getLogger(__name__)

TEMP_KG_DIR = Path(__file__).parent.parent / "output" / "temp" / "kg_payloads"


class BuildAndSaveKGInput(BaseModel):
    """Input for build_and_save_kg tool"""
    monitored_company: str = Field(..., description="Exact knowledge-graph name of the monitored company")
    ongoing_disruption: bool = Field(..., description="The Disruption Monitoring Agent's ongoing_disruption value")
    disrupted_countries: List[str] = Field(default_factory=list, description="involved.countries from the disruption analysis")
    disrupted_industries: List[str] = Field(default_factory=list, description="involved.industries from the disruption analysis")
    disrupted_companies: List[str] = Field(default_factory=list, description="involved.companies from the disruption analysis")
    scope: str = Field(default="country", description='scope from the disruption analysis: "country" or "industries"')
    scenario_id: str = Field(default="default", description="Scenario identifier")


def build_and_save_kg(
    monitored_company: str,
    ongoing_disruption: bool = True,
    disrupted_countries: List[str] = None,
    disrupted_industries: List[str] = None,
    disrupted_companies: List[str] = None,
    scope: str = "country",
    scenario_id: str = "default",
) -> Dict[str, Any]:
    """Build the disrupted supply paths, save them and return their metadata. No query is run when there is no ongoing
    disruption."""
    TEMP_KG_DIR.mkdir(parents=True, exist_ok=True)
    requested = {"countries": disrupted_countries or [], "industries": disrupted_industries or [],
                 "companies": disrupted_companies or [], "scope": scope}
    logger.info("%s: ongoing=%s, %s", monitored_company, ongoing_disruption, requested)

    if ongoing_disruption:
        kg_results = build_disrupted_supply_chains(
            monitored_company=monitored_company,
            disrupted_countries=requested["countries"],
            disrupted_companies=requested["companies"],
            disrupted_industries=requested["industries"],
            scope=scope,
        )
    else:
        kg_results = {f"tier_{t}": [] for t in range(1, 5)}
        kg_results.update({
            "monitored_company": monitored_company,
            "disrupted_countries": [],
            "resolution": None,
            "summary": {"total_disrupted_chains": 0, **{f"tier_{t}_count": 0 for t in range(1, 5)}},
        })
    resolution = kg_results.get("resolution") or {}
    total = kg_results["summary"]["total_disrupted_chains"]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    safe_company = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in monitored_company)
    file_path = TEMP_KG_DIR / f"{scenario_id}_{safe_company}_{timestamp}_kg.json"
    file_path.write_text(json.dumps(kg_results, indent=2, default=str), encoding="utf-8")

    metadata = {
        "success": True,
        "kg_payload_path": str(file_path),
        "monitored_company": kg_results["monitored_company"],
        "ongoing_disruption": bool(ongoing_disruption),
        "scope": resolution.get("scope", scope),
        "disrupted_countries": resolution.get("countries", []),
        "disrupted_industries": resolution.get("industries", []),
        "disrupted_companies": resolution.get("companies", []),
        "unresolved": resolution.get("unresolved", {}),
        "requested": requested,
        "scenario_id": scenario_id,
        "chain_counts": {f"tier_{t}": len(kg_results[f"tier_{t}"]) for t in range(1, 5)},
        "total_chains": total,
        "message": f"Built and saved {total} disrupted supply chains to {file_path}",
    }
    meta_path = TEMP_KG_DIR / f"{scenario_id}_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    logger.info("Saved %s paths to %s", total, file_path)
    return metadata


build_and_save_kg_tool = StructuredTool(
    name="build_and_save_kg",
    description=(
        "Build the disrupted supply chains (Tier-1 to Tier-4) of the monitored company from the knowledge graph "
        "and save them to disk. Pass the disruption analysis fields unchanged. "
        "Returns ONLY metadata (path, resolved names, chain counts) - not the full chains."
    ),
    func=build_and_save_kg,
    args_schema=BuildAndSaveKGInput,
    return_direct=True,
)
