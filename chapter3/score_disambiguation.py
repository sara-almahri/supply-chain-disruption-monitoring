"""Entity disambiguation scores (Section 3.4.1, Table 3.2).

    python chapter3/score_disambiguation.py

Scores the groupings of chapter3/disambiguation/groupings/ against the reference grouping on the entities that appear
both in the groups returned by GPT-4o and in the reference (629 of the 917 entities of nodes.json), for all three
methods. Clustering accuracy matches the predicted groups one-to-one to the reference groups with the Hungarian method
and counts the entities whose predicted group is matched to their reference group (Equation 3.4).

Writes chapter3/scores/disambiguation_scores.json. No model is called.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
GROUPINGS = REPO / "chapter3" / "disambiguation" / "groupings"
SCORES = REPO / "chapter3" / "scores"
METHODS = {"string_matching": "String matching", "tfidf": "TF-IDF", "llm": "LLM-based"}


def group_of(name):
    """{entity index: group number} of a grouping."""
    groups = json.loads((GROUPINGS / f"{name}.json").read_text(encoding="utf-8"))["groups"]
    return {i: g for g, group in enumerate(groups) for i in group["members"]}


def clustering_accuracy(true, predicted):
    """Share of entities whose predicted group is matched to their true group in the best one-to-one matching."""
    t = {g: k for k, g in enumerate(sorted(set(true)))}
    p = {g: k for k, g in enumerate(sorted(set(predicted)))}
    counts = np.zeros((len(t), len(p)), dtype=np.int64)
    for a, b in zip(true, predicted):
        counts[t[a], p[b]] += 1
    rows, cols = linear_sum_assignment(-counts)
    return counts[rows, cols].sum() / len(true)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    reference = group_of("reference")
    scored = sorted(set(group_of("llm")) & set(reference))
    results = {}
    for name, label in METHODS.items():
        predicted = group_of(name)
        labels = [predicted[i] for i in scored]
        results[name] = {"method": label, "entities_before": len(scored), "entities_after": len(set(labels)),
                         "clustering_accuracy": clustering_accuracy([reference[i] for i in scored], labels)}
    SCORES.mkdir(exist_ok=True)
    target = SCORES / "disambiguation_scores.json"
    target.write_text(json.dumps({"scored_entities": scored, "results": results}, indent=1))
    print(f"Wrote {target.relative_to(REPO)}")
    for r in results.values():
        print(f"{r['method']:16s} {r['entities_before']} -> {r['entities_after']} entities, "
              f"clustering accuracy {r['clustering_accuracy']:.3f}")


if __name__ == "__main__":
    main()
