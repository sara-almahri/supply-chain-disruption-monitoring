"""Figure 4.7: the supply network around Mercedes-Benz Group AG.

    python figures/figures_network_snapshot.py

Figure 4.7 is a view of the supply network (dataset/supply_network.csv) in the Neo4j Browser after
scripts/load_network.py: the whole network, and Mercedes-Benz Group AG with its Tier-1 suppliers and its country. The
same view is shown in the Neo4j Browser by the query

    MATCH (m:Company {name: "Mercedes-Benz Group AG"})
    OPTIONAL MATCH (s:Company)-[r:suppliesTo]->(m)
    OPTIONAL MATCH (m)-[l:locatedIn]->(c:Country)
    RETURN m, s, r, l, c

This script reads the same nodes and links from the network file, writes them to figures/output/ as
network-snapshot-nodes.csv and network-snapshot-links.csv, and draws them (network-snapshot.pdf and .png).
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from figures import style as fs  # noqa: E402
from offline import kg  # noqa: E402

FIRM = "Mercedes-Benz Group AG"


def main():
    fs.apply()
    net = kg.load()
    suppliers = sorted(net.suppliers[FIRM])
    country = net.located_in(FIRM)[0]
    fs.OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(fs.OUTPUT / "network-snapshot-nodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "label", "industry", "country"])
        w.writerow([FIRM, "Company", net.industry[FIRM], country])
        w.writerows([s, "Company", net.industry[s], net.located_in(s)[0]] for s in suppliers)
        w.writerow([country, "Country", "", ""])
    with open(fs.OUTPUT / "network-snapshot-links.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "relationship", "target"])
        w.writerows([s, "suppliesTo", FIRM] for s in suppliers)
        w.writerow([FIRM, "locatedIn", country])

    fig, ax = fs.plt.subplots(figsize=(fs.TEXT_WIDTH, fs.TEXT_WIDTH))
    angles = np.linspace(0, 2 * np.pi, len(suppliers) + 1, endpoint=False)
    for (name, a) in zip(suppliers + [country], angles):
        x, y = np.cos(a), np.sin(a)
        ax.plot([0, x], [0, y], color="#BBBBBB", lw=0.5, zorder=1)
        colour = fs.COLOURS["second"] if name == country else "#F4B6A8"
        ax.scatter(x, y, s=60, color=colour, zorder=2)
        ax.text(1.08 * x, 1.08 * y, name, fontsize=4.5, ha="left" if x >= 0 else "right", va="center",
                rotation=np.degrees(a) if x >= 0 else np.degrees(a) - 180, rotation_mode="anchor")
    ax.scatter(0, 0, s=220, color=fs.COLOURS["ground_truth"], zorder=3)
    ax.text(0, -0.09, FIRM, fontsize=7, ha="center", va="top")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")
    print("Wrote", fs.save(fig, fs.OUTPUT / "network-snapshot"), f"({len(suppliers)} Tier-1 suppliers and {country})")


if __name__ == "__main__":
    main()
