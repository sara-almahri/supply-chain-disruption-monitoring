"""Recompute the ground truth of Chapters 4 and 5 from the specifications and compare it with the stored files.

    python -m offline.check_references [--set scenarios|benchmark|all]

For every item, the label, the disrupted paths of each tier, the Tier-1 risk scores and the expected CSCO actions are
computed on the supply network (dataset/supply_network.csv) with NetworkX, without Neo4j or a language model, and
compared with the stored ground truth: the 30 scenarios of Chapter 5 (evaluation/scenarios/ground_truth) and the 1,117
items of the relevance benchmark of Chapter 4 (evaluation/relevance_benchmark/ground_truth). Nothing is written.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.relevance_benchmark.ground_truth import GROUND_TRUTH as BENCHMARK, compute  # noqa: E402
from evaluation.relevance_benchmark.specify import SPECIFICATIONS as BENCHMARK_SPECIFICATIONS  # noqa: E402
from evaluation.relevance_benchmark.test_set import test_items  # noqa: E402
from offline import kg, names  # noqa: E402
from scripts.generate_ground_truth import GROUND_TRUTH, SCENARIOS, SPECIFICATIONS, ground_truth  # noqa: E402

TIERS = ("tier_1", "tier_2", "tier_3", "tier_4")
TOL = 1e-4


def paths(gt):
    return {t: sorted(tuple((n["company"], n["country"], n["industry"]) for n in p) for p in gt["kg_results"].get(t, []))
            for t in TIERS}


def differences(computed, stored):
    """Fields in which the recomputed ground truth differs from the stored one; empty if they agree."""
    out = []
    if computed["scenario_metadata"]["label"] != stored["scenario_metadata"]["label"]:
        out.append("label")
    if paths(computed) != paths(stored):
        out.append("paths")
    s0 = stored["risk_assessment"].get("supplier_risk_scores") or {}
    s1 = computed["risk_assessment"].get("supplier_risk_scores") or {}
    if set(s0) != set(s1) or any(abs(s0[k] - s1[k]) > TOL for k in s0):
        out.append("risk scores")
    if computed["expected_decisions"] != stored["expected_decisions"]:
        out.append("actions")
    return out


def check_scenarios(net, resolver):
    specs = json.loads(SPECIFICATIONS.read_text())["articles"]
    result = {}
    for scenario in json.loads(SCENARIOS.read_text()):
        sid = scenario["scenario_id"]
        computed = ground_truth(net, resolver, sid, scenario["monitored_company"], specs[sid.split("_")[1]])
        result[sid] = differences(computed, json.loads((GROUND_TRUTH / f"{sid}.json").read_text()))
    return result


def check_benchmark(net, resolver):
    specs = {s["item_id"]: s for s in json.loads(BENCHMARK_SPECIFICATIONS.read_text())["items"]}
    return {i: differences(compute(net, resolver, specs[i]), json.loads((BENCHMARK / f"{i}.json").read_text()))
            for i in test_items()}


def report(name, result):
    bad = {k: v for k, v in result.items() if v}
    print(f"{name}: {len(result) - len(bad)} of {len(result)} items reproduced"
          + ("" if not bad else f"; differences in {bad}"))
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=("scenarios", "benchmark", "all"), default="all")
    args = ap.parse_args()
    net = kg.load()
    resolver = names.Resolver(net)
    ok = True
    if args.set in ("scenarios", "all"):
        ok &= report("Chapter 5 scenarios", check_scenarios(net, resolver))
    if args.set in ("benchmark", "all"):
        ok &= report("Chapter 4 relevance benchmark", check_benchmark(net, resolver))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
