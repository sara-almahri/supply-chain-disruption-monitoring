"""Figure 4.8: the Tier-2 disrupted paths of the case study (Section 4.5).

    python figures/figures_case_study.py

Reads evaluation/results/case_study/tool_outputs/disrupted_paths.json and writes casestudy-tier2-paths (.pdf and .png)
to figures/output/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from figures import style as fs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

PATHS = ROOT / "evaluation" / "results" / "case_study" / "tool_outputs" / "disrupted_paths.json"
DISRUPTED = "#CC3311"
SHORT = {"United Kingdom": "UK"}
NEUTRAL = "#33415C"


def node(ax, x, y, name, sub, colour, width=2.95):
    box = FancyBboxPatch((x - width / 2, y - 0.3), width, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=0.8, edgecolor=colour, facecolor="white", zorder=3)
    ax.add_patch(box)
    ax.text(x, y + 0.09, name, ha="center", va="center", fontsize=8, color=fs.COLOURS["text"], zorder=4)
    ax.text(x, y - 0.14, sub, ha="center", va="center", fontsize=6.5, color="#555555", style="italic", zorder=4)


def tier2_paths(payload):
    chains = payload["tier_2"]
    tier1 = list(dict.fromkeys(c[1]["company"] for c in chains))
    tier2 = list(dict.fromkeys(c[2]["company"] for c in chains))
    info = {n["company"]: n for c in chains for n in c}
    focal = chains[0][0]
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH, 2.9))
    xs = (0.0, 3.75, 7.5)
    y1 = {n: 2.0 - i for i, n in enumerate(tier1)}
    y2 = {n: 2.0 - i for i, n in enumerate(tier2)}
    for c in chains:
        a, b = c[1]["company"], c[2]["company"]
        ax.plot([xs[0] + 1.48, xs[1] - 1.48], [0, y1[a]], color="#999999", lw=0.7, zorder=1)
        ax.plot([xs[1] + 1.48, xs[2] - 1.48], [y1[a], y2[b]], color=DISRUPTED, lw=1.0, zorder=1)
    node(ax, xs[0], 0, focal["company"], f"{focal['country']}, monitored firm", NEUTRAL)
    for n, y in y1.items():
        node(ax, xs[1], y, n, f"{SHORT.get(info[n]['country'], info[n]['country'])}, {info[n]['industry']}", NEUTRAL)
    for n, y in y2.items():
        node(ax, xs[2], y, n, f"{info[n]['country']}, {info[n]['industry']}", DISRUPTED)
    for x, label in zip(xs, ("Tier 0", "Tier 1", "Tier 2 (disrupted)")):
        ax.text(x, 2.75, label, ha="center", va="center", fontsize=8.5, color=fs.COLOURS["text"])
    ax.set_xlim(-1.55, 9.05)
    ax.set_ylim(-2.45, 3.0)
    ax.axis("off")
    return fs.save(fig, fs.OUTPUT / "casestudy-tier2-paths")


def main():
    fs.apply()
    print("Wrote", tier2_paths(json.loads(PATHS.read_text())))


if __name__ == "__main__":
    main()
