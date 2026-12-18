"""
The risk assessment of a disruption: the risk score of every exposed Tier-1 supplier (Equation 4.1, offline/risk.py)
with the counts, countries and components that explain it.

The same function serves the Risk Manager's tool (tools/tier1_comprehensive_risk_tool.py) and the ground truth of
Chapters 4 and 5 (scripts/generate_ground_truth.py).
"""

from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, List, Set, Tuple

from offline import kg, names, risk

METHODOLOGY = {
    "focus": "Tier-1 supplier risk, aggregated from downstream disruptions up to Tier-4.",
    "metrics": {
        "Disruption Exposure": (
            "Weighted count of unique disrupted suppliers reachable from each Tier-1 "
            "(Tier-1→Tier-4 weights: 1.0, 0.75, 0.5, 0.35)."
        ),
        "Dependency Ratio": (
            "Share of the supplier's own upstream network (the supplier and companies "
            "on simple paths of length 1-3 from it) that is disrupted."
        ),
        "Downstream Criticality": "Average centrality/PageRank scores of disrupted downstream suppliers.",
        "Tier-1 Centrality": "Importance of the Tier-1 node within the monitored company's network.",
        "Depth": "Maximum tier at which disruptions are observed in the supplier's chain.",
    },
    "risk_formula": (
        "Risk = 0.35×Exposure + 0.25×Dependency + 0.20×Downstream Criticality "
        "(max of centrality & pagerank signals) + 0.10×Tier-1 Centrality + 0.10×Depth."
    ),
}


@lru_cache(maxsize=1)
def default_network() -> kg.Network:
    return kg.load()


class Exposure:
    """What the disrupted paths through one Tier-1 supplier reach. Tier k of a path is its k-th company."""

    def __init__(self) -> None:
        self.downstream: Set[str] = set()
        self.disrupted: Dict[int, Set[Tuple[str, str]]] = {t: set() for t in range(1, kg.MAX_TIER + 1)}
        self.countries: Counter = Counter()

    def add(self, path: List[Dict[str, Any]]) -> None:
        self.downstream.update(node["company"] for node in path[1:])
        last = path[-1]
        self.disrupted[len(path) - 1].add((last["company"], last["country"]))
        self.countries[last["country"]] += 1

    def counts(self) -> Dict[int, int]:
        return {t: len(companies) for t, companies in self.disrupted.items()}


def exposures(paths: Dict[str, Any]) -> Dict[str, Exposure]:
    out: Dict[str, Exposure] = {}
    for t in range(1, kg.MAX_TIER + 1):
        for path in paths.get(f"tier_{t}") or []:
            out.setdefault(path[1]["company"], Exposure()).add(path)
    return out


def recommendation(levels: Counter) -> str:
    if not sum(levels.values()):
        return "NO EXPOSURE: No Tier-1 supplier has a disrupted supply path. MAINTAIN_STANDARD for all."
    parts = []
    if levels["HIGH"]:
        parts.append(f"{levels['HIGH']} Tier-1 supplier(s) score 0.60 or above (HIGH): REPLACE_SUPPLIER.")
    if levels["MEDIUM"]:
        parts.append(f"{levels['MEDIUM']} Tier-1 supplier(s) score 0.45 to below 0.60 (MEDIUM): INCREASE_MONITORING.")
    if not parts:
        return "LOW RISK: No Tier-1 supplier scores 0.45 or above. MAINTAIN_STANDARD for all."
    prefix = "HIGH PRIORITY: " if levels["HIGH"] else "MODERATE RISK: "
    return prefix + " ".join(parts) + " All other Tier-1 suppliers: MAINTAIN_STANDARD."


def assess(firm: str, paths: Dict[str, Any], disruption: Dict[str, Any], net=None, resolver=None) -> Dict[str, Any]:
    """Risk assessment of the monitored firm for its disrupted paths.

    paths holds the disrupted paths of each tier (tier_1 to tier_4); disruption holds the scope and, under "involved",
    the disrupted countries, industries and companies.
    """
    net = net or default_network()
    resolver = resolver or names.default_resolver()
    involved = disruption.get("involved", {})
    match = resolver.disruption(involved.get("countries", []), involved.get("industries", []),
                                involved.get("companies", []), scope=disruption.get("scope", "country"))["match"]
    edges = kg.metrics_graph_edges(net, firm, "simple")
    scores, components = risk.risk_scores(paths, firm, edges, net=net, countries=match["countries"],
                                          companies=match["companies"], industries=match["industries"])

    exposed = exposures(paths)
    profiles = []
    for supplier, exposure in exposed.items():
        counts = exposure.counts()
        profiles.append({
            "supplier": supplier,
            "risk_score": scores[supplier],
            "risk_level": risk.risk_level(scores[supplier]),
            "disrupted_counts_by_tier": counts,
            "total_unique_disrupted_suppliers": sum(counts.values()),
            "max_disruption_tier": max(t for t, n in counts.items() if n),
            "downstream_supplier_count": len(exposure.downstream),
            "top_disrupted_countries": exposure.countries.most_common(5),
            "component_breakdown": components[supplier],
        })
    profiles.sort(key=lambda p: p["risk_score"], reverse=True)
    critical = [{"company": p["supplier"],
                 **{k: p[k] for k in ("risk_score", "risk_level", "component_breakdown", "disrupted_counts_by_tier")}}
                for p in profiles if p["risk_level"] == "HIGH"]

    levels = Counter(p["risk_level"] for p in profiles)
    chains = {t: len(paths.get(f"tier_{t}") or []) for t in range(1, kg.MAX_TIER + 1)}
    disrupted = {path[-1]["company"] for t in chains for path in paths.get(f"tier_{t}") or []}
    return {
        "company_name": firm,
        "generated_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        "supplier_risk_scores": scores,
        "tier1_risk_profiles": profiles,
        "critical_suppliers": critical,
        "expected_critical_suppliers": [c["company"] for c in critical],
        "risk_metrics_summary": {
            "total_tier1_suppliers": len(profiles),
            "high_risk_suppliers": levels["HIGH"],
            "medium_risk_suppliers": levels["MEDIUM"],
            "low_risk_suppliers": levels["LOW"],
            "risk_thresholds": {"high": 0.6, "medium": 0.45, "low": 0.0},
            "highest_risk_score": max(scores.values()) if scores else 0.0,
            "average_risk_score": sum(scores.values()) / len(scores) if scores else 0.0,
        },
        "kg_summary": {
            "monitored_company": firm,
            "disrupted_countries": involved.get("countries", []),
            "summary": {
                "total_disrupted_chains": sum(chains.values()),
                **{f"tier_{t}_chain_count": n for t, n in chains.items()},
                "unique_disrupted_companies": len(disrupted),
            },
        },
        "disruption_summary": disruption,
        "methodology": METHODOLOGY,
        "recommendation": recommendation(levels),
    }
