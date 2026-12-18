#!/usr/bin/env python3
"""The ground truth of the 30 scenarios of Chapter 5 (evaluation/scenarios/ground_truth).

    python -m scripts.generate_ground_truth

The ground truth is computed on the supply network (dataset/supply_network.csv) from the article specifications in
evaluation/scenarios/scenario_specifications.json. A path is disrupted when its last company is a named disrupted
company, or is located in a disrupted country and, where the event is confined to named industries, operates in one of
them; no company appears twice on a path. Risk scores and levels follow Equation 4.1. The action expected of the CSCO
Agent for every scored Tier-1 supplier is stored in "expected_decisions".

Writes evaluation/scenarios/ground_truth/<scenario>.json. No model is called and no Neo4j instance is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import alert, expected_action  # noqa: E402
from offline import kg, names, risk_assessment  # noqa: E402

FOLDER = ROOT / "evaluation" / "scenarios"
GROUND_TRUTH = FOLDER / "ground_truth"
SPECIFICATIONS = FOLDER / "scenario_specifications.json"
SCENARIOS = FOLDER / "scenarios.json"
TIERS = ("tier_1", "tier_2", "tier_3", "tier_4")


def ground_truth(net, resolver, item_id: str, firm: str, spec: dict) -> dict:
    """Label, disrupted paths, risk assessment and expected actions of one article specification for one firm."""
    analysis = {
        "ongoing_disruption": spec["ongoing_disruption"],
        "type": spec["type"] if spec["ongoing_disruption"] else "None",
        "scope": spec["scope"],
        "involved": {k: sorted(spec[k]) for k in ("countries", "industries", "companies")},
    }
    resolution = resolver.disruption(spec["countries"], spec["industries"], spec["companies"], scope=spec["scope"])
    match = resolution.pop("match")
    if spec["ongoing_disruption"]:
        paths = kg.disrupted_chains(net, firm, match["countries"], match["companies"], mode="simple",
                                    industries=match["industries"])
    else:
        paths = kg.disrupted_chains(net, firm, [], [], mode="simple")
    paths["resolution"] = resolution
    assessment = risk_assessment.assess(firm, paths, analysis, net=net, resolver=resolver)
    for k in ("generated_at", "methodology", "recommendation"):
        assessment.pop(k)
    return {
        "disruption_analysis": analysis,
        "kg_results": paths,
        "risk_assessment": assessment,
        "expected_decisions": {s: expected_action(v) for s, v in sorted(assessment["supplier_risk_scores"].items())},
        "scenario_metadata": {"scenario_id": item_id, "label": alert(paths)},
    }


def main():
    net = kg.load()
    resolver = names.Resolver(net)
    specs = json.loads(SPECIFICATIONS.read_text())["articles"]
    GROUND_TRUTH.mkdir(parents=True, exist_ok=True)
    labels = {}
    for scenario in json.loads(SCENARIOS.read_text()):
        sid = scenario["scenario_id"]
        gt = ground_truth(net, resolver, sid, scenario["monitored_company"], specs[sid.split("_")[1]])
        (GROUND_TRUTH / f"{sid}.json").write_text(json.dumps(gt, indent=2, default=str))
        labels[sid] = gt["scenario_metadata"]["label"]
        print(sid, [len(gt["kg_results"][t]) for t in TIERS], "suppliers",
              len(gt["risk_assessment"]["supplier_risk_scores"]), "label", labels[sid], flush=True)
    print(f"{sum(labels.values())} positive and {len(labels) - sum(labels.values())} negative scenarios")


if __name__ == "__main__":
    main()
