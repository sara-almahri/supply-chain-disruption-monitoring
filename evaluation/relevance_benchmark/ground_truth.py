"""Ground truth of the relevance benchmark, computed from each item's specification (Section 4.4.1, Appendix C.6).

    python -m evaluation.relevance_benchmark.ground_truth

The label, the disrupted paths (no company twice), the Tier-1 risk scores and the expected CSCO actions are computed by
the function of scripts/generate_ground_truth.py, before any article is written. Each item is checked against the
property its type requires, and the script stops if one fails:
  P   positive, and the lowest disrupted tier is the intended tier;
  N1  negative (no ongoing disruption);
  N2  negative, in a country in none of the three networks;
  N3  negative, and positive at the intended tier if the same disruption were ongoing;
  N4  negative, and positive if the same disruption affected the whole country.
Writes evaluation/relevance_benchmark/ground_truth/<item>.json for the items of test_set.json. No model is called.
"""
import argparse
import json
from collections import Counter

from evaluation.relevance_benchmark.specify import FOLDER, SPECIFICATIONS, Frame
from evaluation.relevance_benchmark.test_set import test_items
from offline import kg, names
from scripts.generate_ground_truth import ground_truth

GROUND_TRUTH = FOLDER / "ground_truth"


def lowest_tier(gt):
    paths = gt["kg_results"]
    return next((t for t in range(1, kg.MAX_TIER + 1) if paths.get(f"tier_{t}")), None)


def compute(net, resolver, spec):
    return ground_truth(net, resolver, spec["item_id"], spec["firm"], spec)


def check(net, resolver, fr, spec, gt):
    t = spec["item_type"]
    label = gt["scenario_metadata"]["label"]
    if t == "P":
        return label and lowest_tier(gt) == spec["intended_tier"]
    if t in ("N1", "N2") and label:
        return False
    if t == "N2":
        return spec["countries"][0] in fr.outside
    if t == "N3":
        alt = dict(spec, ongoing_disruption=True)
        g2 = compute(net, resolver, alt)
        return not label and g2["scenario_metadata"]["label"] and lowest_tier(g2) == spec["intended_tier"]
    if t == "N4":
        alt = dict(spec, scope="country")
        g2 = compute(net, resolver, alt)
        return not label and bool(g2["scenario_metadata"]["label"])
    return not label


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    specs = {s["item_id"]: s for s in json.loads(SPECIFICATIONS.read_text())["items"]}
    net = kg.load()
    resolver = names.Resolver(net)
    frame = Frame(net)
    GROUND_TRUTH.mkdir(exist_ok=True)
    failed, labels = [], Counter()
    for item_id in test_items():
        spec = specs[item_id]
        gt = compute(net, resolver, spec)
        if not check(net, resolver, frame, spec, gt):
            failed.append(item_id)
            continue
        meta = gt["scenario_metadata"]
        meta.update(item_type=spec["item_type"], lowest_tier=lowest_tier(gt))
        (GROUND_TRUTH / f"{item_id}.json").write_text(json.dumps(gt, indent=1, ensure_ascii=False))
        labels[f"{spec['item_type']}: {'positive' if meta['label'] else 'negative'}"] += 1
    print(json.dumps(dict(sorted(labels.items())), indent=1))
    if failed:
        raise SystemExit(f"{len(failed)} items fail the check of their type: {failed}")


if __name__ == "__main__":
    main()
