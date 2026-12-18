"""
Drawing of the disrupted supply network, used by the Network Visualizer Agent.

The companies are placed from left to right by tier. The monitored company, disrupted companies and other companies
have different colours, and every link is labelled with a product or an industry. The drawing is saved as a PNG file
with an HTML page that shows it.
"""

import html
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

logger = logging.getLogger(__name__)

MONITORED, DISRUPTED, OTHER, LINK = "#FFD700", "#DC143C", "#4A90E2", "#7F8C8D"
MAX_TIER = 4


class NetworkDrawingInput(BaseModel):
    """Input of the drawing tool."""
    product_map: List[Dict[str, Any]] = Field(..., description="Supply links with supplier, customer and product")
    disrupted_countries: Optional[List[str]] = Field(None, description="List of disrupted countries")
    main_company: Optional[str] = Field(None, description="Monitored company (Tier 0)")
    disruption_type: Optional[str] = Field(None, description="Type of the disruption")


def _short(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 3] + "..."


def tiers_of(graph: nx.DiGraph, main_company: str) -> Dict[str, int]:
    """Tier of every company within four links upstream of the monitored company (links run supplier -> customer)."""
    tiers = {main_company: 0}
    queue = deque([main_company])
    while queue:
        customer = queue.popleft()
        if tiers[customer] == MAX_TIER:
            continue
        for supplier in graph.predecessors(customer):
            if supplier not in tiers:
                tiers[supplier] = tiers[customer] + 1
                queue.append(supplier)
    return tiers


def draw_disrupted_network(
    product_map: List[Dict[str, Any]],
    disrupted_countries: Optional[List[str]] = None,
    main_company: Optional[str] = None,
    disruption_type: Optional[str] = None,
) -> str:
    """Draw the supply links and return the path of the HTML page, in visualizations/ of the working directory."""
    disrupted_countries = set(disrupted_countries or [])
    main_company = main_company or "Tesla Inc"
    graph, country = nx.DiGraph(), {}
    for link in product_map:
        supplier, customer = link.get("supplier_name", "").strip(), link.get("customer_name", "").strip()
        if not supplier or not customer:
            continue
        country.setdefault(supplier, link.get("supplier_country", "Unknown"))
        country.setdefault(customer, link.get("customer_country", "Unknown"))
        if not graph.has_edge(supplier, customer):
            graph.add_edge(supplier, customer, product=str(link.get("product", "")))
    if main_company not in graph:
        raise ValueError(f"{main_company} is on none of the {len(product_map)} links")

    tiers = tiers_of(graph, main_company)
    graph = graph.subgraph(tiers).copy()
    by_tier = defaultdict(list)
    for company, tier in sorted(tiers.items()):
        by_tier[tier].append(company)
    position = {c: (4 * tier, 2 * (i - len(companies) / 2))
                for tier, companies in by_tier.items() for i, c in enumerate(companies)}
    disrupted = {c for c in graph if country[c] in disrupted_countries}

    fig, ax = plt.subplots(figsize=(24, 16), dpi=150)
    nodes = list(graph)
    sizes = [3000 if c == main_company else 2000 if c in disrupted else 1500 for c in nodes]
    edges = list(graph.edges)
    hit = [s in disrupted or c in disrupted for s, c in edges]
    nx.draw_networkx_edges(graph, position, nodelist=nodes, edgelist=edges, ax=ax, node_size=sizes, arrowsize=30,
                           edge_color=[DISRUPTED if h else LINK for h in hit], width=[4 if h else 2 for h in hit],
                           connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_nodes(graph, position, nodelist=nodes, node_size=sizes, ax=ax, edgecolors="black", linewidths=3,
                           node_color=[MONITORED if c == main_company else DISRUPTED if c in disrupted else OTHER
                                       for c in nodes])
    nx.draw_networkx_labels(graph, position, ax=ax, font_size=10, font_weight="bold",
                            labels={c: f"{_short(c, 25)}\n[T{tiers[c]}] {country[c]}" for c in nodes})
    nx.draw_networkx_edge_labels(graph, position, ax=ax, font_size=9, font_color="#2C3E50",
                                 edge_labels={(s, c): _short(d["product"], 30) for s, c, d in graph.edges(data=True)})
    top = max(y for _, y in position.values()) + 3
    for tier in by_tier:
        ax.text(4 * tier, top, f"Tier {tier}", fontsize=16, fontweight="bold", ha="center")
    ax.set_title(f"Disrupted supply network of {main_company}\nDisruption: {disruption_type or 'not stated'}; "
                 f"countries: {', '.join(sorted(disrupted_countries)) or 'none'}", fontsize=20, pad=20)
    ax.legend(handles=[mpatches.Patch(facecolor=colour, edgecolor="black", label=label) for colour, label in (
        (MONITORED, f"{main_company} (Tier 0)"), (DISRUPTED, "Disrupted company or link"), (OTHER, "Other company"))],
        loc="upper right", fontsize=14)
    ax.axis("off")

    folder = Path("visualizations")
    folder.mkdir(exist_ok=True)
    name = "disrupted_network_" + "".join(ch if ch.isalnum() else "_" for ch in main_company)
    fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    title = html.escape(f"Disrupted supply network of {main_company}")
    page = folder / f"{name}.html"
    page.write_text(f'<!DOCTYPE html>\n<html lang="en">\n<head><meta charset="UTF-8"><title>{title}</title></head>\n'
                    f'<body><h1>{title}</h1><img src="{name}.png" alt="{title}" style="max-width:100%"></body>\n</html>\n',
                    encoding="utf-8")
    logger.info("Wrote %s", page)
    return str(page.resolve())


networkx_professional_visualization_tool = StructuredTool(
    name="networkx_professional_supply_chain_visualizer",
    description="Draws the disrupted supply network by tier, with products or industries on the links, and saves PNG "
                "and HTML files.",
    func=draw_disrupted_network,
    args_schema=NetworkDrawingInput,
)
