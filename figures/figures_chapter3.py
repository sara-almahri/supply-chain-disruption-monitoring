"""Figures 3.7 and 3.8: entities and relations of each type in the ground truth and extracted by GPT-4o.

    python figures/figures_chapter3.py

Reads chapter3/scores/extraction_scores.json (chapter3/score_extraction.py) and writes to figures/output/ (.pdf and
.png) ground-truth-entities and ground-truth-relations (Figure 3.7) and extracted-entities and extracted-relations
(Figure 3.8). Every annotated or extracted item is counted, as in Table 3.3; error bars are one standard deviation over
the ten runs.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from figures import style as fs  # noqa: E402

ENTITY_TYPES = [("company", "Company"), ("product", "Product"), ("location", "Location"), ("material", "Material"),
                ("person", "Person"), ("mine", "Mine")]
RELATION_TYPES = [("locatedin", "locatedIn"), ("owns", "owns"), ("produces", "produces"), ("suppliesto", "suppliesTo")]


def ground_truth(counts, types, path):
    fig, ax = fs.plt.subplots(figsize=(fs.HALF_WIDTH, fs.HEIGHT))
    vals = [counts["ground_truth"][k] for k, _ in types]
    bars = ax.bar(range(len(types)), vals, width=0.62, color=fs.COLOURS["ground_truth"])
    ax.set_xticks(range(len(types)), [lab for _, lab in types], rotation=30, ha="right")
    ax.set_ylabel("Number of items")
    ax.set_ylim(0, max(vals) * 1.15)
    fs.label_bars(ax, bars, vals)
    return fs.save(fig, path)


def extracted(counts, types, path):
    fig, ax = fs.plt.subplots(figsize=(fs.HALF_WIDTH, fs.HEIGHT))
    x = np.arange(len(types))
    w = 0.38
    g = [counts["ground_truth"][k] for k, _ in types]
    m = [counts["extracted"][k]["mean"] for k, _ in types]
    s = [counts["extracted"][k]["sd"] for k, _ in types]
    b1 = ax.bar(x - w / 2, g, w, color=fs.COLOURS["ground_truth"], label="Ground truth")
    b2 = ax.bar(x + w / 2, m, w, yerr=s, color=fs.COLOURS["system"], label="Extracted (mean of 10 runs)",
                error_kw={"elinewidth": 0.6, "ecolor": fs.COLOURS["text"]})
    ax.set_xticks(x, [lab for _, lab in types], rotation=30, ha="right")
    ax.set_ylabel("Number of items")
    ax.set_ylim(0, max(g + m) * 1.15)
    fs.label_bars(ax, b1, g)
    for bar, v, sd in zip(b2, m, s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.012 * ax.get_ylim()[1], f"{v:.0f}",
                ha="center", va="bottom", fontsize=7, color=fs.COLOURS["text"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2, columnspacing=1.0)
    return fs.save(fig, path)


def main():
    counts = json.loads((REPO / "chapter3" / "scores" / "extraction_scores.json").read_text())["item_counts"]
    fs.apply()
    for p in (ground_truth(counts, ENTITY_TYPES, fs.OUTPUT / "ground-truth-entities"),
              ground_truth(counts, RELATION_TYPES, fs.OUTPUT / "ground-truth-relations"),
              extracted(counts, ENTITY_TYPES, fs.OUTPUT / "extracted-entities"),
              extracted(counts, RELATION_TYPES, fs.OUTPUT / "extracted-relations")):
        print("Wrote", p)


if __name__ == "__main__":
    main()
