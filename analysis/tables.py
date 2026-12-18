"""Prints the tables of the thesis from the network and the score files.

    python -m analysis.tables [--chapter 3|4|5]

Table 4.4 is computed from dataset/supply_network.csv, Table 4.8 is read from the stored case-study run, and the other
tables are read from the files that the scoring scripts write. No model is called.
"""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from offline import kg

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evaluation" / "results"
FIRMS = ("Tesla Inc", "Mercedes-Benz Group AG", "Bayerische Motoren Werke AG")
MODELS = ("gpt-4o", "gpt-4.1", "gpt-5-mini")
ENTITY_TYPES = ("company", "location", "material", "mine", "person", "product")
RELATION_TYPES = {"locatedin": "locatedIn", "owns": "owns", "produces": "produces", "suppliesto": "suppliesTo"}
CONFIGURATIONS = {"framework_prompt": "Zero-shot, framework prompt", "few_shot": "Few-shot, two demonstrations",
                  "reworded": "Zero-shot, reworded", "gpt-4": "GPT-4", "o3-mini": "o3-mini", "gpt-5.5": "GPT-5.5"}


def read(path):
    return json.loads(path.read_text())


def mean_sd(x, digits=3):
    return f"{x['mean']:.{digits}f} ± {x['sd']:.{digits}f}"


def interval(lo, hi):
    return f"[{lo:.3f}, {hi:.3f}]" if hi - lo > 1e-12 else "–"


# Each function returns (header, rows) with the values as printed in the thesis.

def table_3_1():
    s = read(ROOT / "chapter3" / "scores" / "extraction_scores.json")
    rows = []
    for task, labels in (("NER", {**{t: t for t in ENTITY_TYPES}, "overall": "entities overall"}),
                         ("RE", {**RELATION_TYPES, "overall": "relations overall"})):
        for key, label in labels.items():
            prf, mcc = s["pooled_prf"][f"{task} {key}"], s["decisions"][f"{task} {key}"]["mcc"]
            rows.append([label, *(mean_sd(prf[m]) for m in ("p", "r", "f1")), mean_sd(mcc)])
    return ["Type", "Precision", "Recall", "F1", "MCC"], rows


def table_3_3():
    c = read(ROOT / "chapter3" / "scores" / "extraction_scores.json")["item_counts"]
    labels = {"company": "company", "product": "product", "location": "location", "material": "material",
              "person": "person", "mine": "mine", "entities": "entities overall", **RELATION_TYPES,
              "relations": "relations overall"}
    return ["Type", "Ground truth", "Extracted"], [[v, f"{c['ground_truth'][k]:,}", mean_sd(c["extracted"][k], 0)]
                                                   for k, v in labels.items()]


def _comparison(configuration, documents):
    s = read(ROOT / "chapter3" / "scores" / "comparison_scores.json")["configurations"][configuration][documents]
    return [x for row in ("NER overall", "RE overall")
            for x in (mean_sd(s[row]["pooled_prf"]["f1"]), f"{s[row]['mcc']:.3f} ± {s[row]['mcc_sd']:.3f}")]


def table_3_4():
    return (["Configuration", "Entity F1", "Entity MCC", "Relation F1", "Relation MCC"],
            [[label, *_comparison(key, "comparison_documents")] for key, label in CONFIGURATIONS.items()])


def table_3_2():
    s = read(ROOT / "chapter3" / "scores" / "disambiguation_scores.json")["results"]
    methods = ("string_matching", "tfidf", "llm")
    return (["", "String matching", "TF-IDF", "LLM-based (proposed)"],
            [["Entities before disambiguation", *(str(s[m]["entities_before"]) for m in methods)],
             ["Entities after disambiguation", *(str(s[m]["entities_after"]) for m in methods)],
             ["Clustering accuracy", *(f"{s[m]['clustering_accuracy']:.3f}" for m in methods)]])


def second_set():
    """Section 3.4.2: the second set of three runs with the framework prompt, on all 17 documents."""
    return (["Runs", "Entity F1", "Entity MCC", "Relation F1", "Relation MCC"],
            [["second set of three", *_comparison("framework_prompt", "all_documents")]])


def table_4_4():
    net = kg.load()
    rows = []
    for firm in FIRMS:
        seen, front, counts = {firm}, [firm], []
        for _ in range(kg.MAX_TIER):
            front = [s for s in dict.fromkeys(s for c in front for s in net.suppliers.get(c, ())) if s not in seen]
            seen.update(front)
            counts.append(str(len(front)))
        rows.append([firm, *counts])
    return ["Company", "Tier-1", "Tier-2", "Tier-3", "Tier-4"], rows


def _benchmark():
    return read(RESULTS / "relevance_benchmark" / "scores.json")


def table_4_5():
    s = _benchmark()
    systems = [(s["pipeline"]["counts"], s["pipeline"]), (s["comparison"]["counts"], None),
               (s["pipeline"]["baselines"]["always_alert"], None)]
    rows = [["False alerts", *(str(c["fp"]) for c, _ in systems)]]
    for m in ("precision", "recall", "specificity", "f1", "mcc"):
        cells = [f"{c[m]:.3f}" for c, _ in systems]
        if m == "mcc":
            cells[0] += f" [{s['pipeline']['mcc']['lo']:.3f}, {s['pipeline']['mcc']['hi']:.3f}]"
        rows.append([m.upper() if m in ("f1", "mcc") else m.capitalize(), *cells])
    return ["", "Pipeline", "Comparison", "Alert on all"], rows


def table_4_6():
    a = _benchmark()["agents_on_positives"]
    labels = {"type": "Disruption type", "scope": "Scope", "countries": "Countries", "industries": "Industries",
              "companies": "Companies", "paths": "Disrupted paths", "risk_level": "Risk level", "action": "Action"}
    rows = []
    for k, label in labels.items():
        sets = "precision" in a[k]
        rows.append([label, *(f"{a[k][m]:.3f}" if sets else "–" for m in ("precision", "recall", "f1")),
                     "–" if sets else f"{a[k]['accuracy_mean']:.3f}", f"{a[k]['mcc_mean']:.3f}"])
    return ["Decision", "Precision", "Recall", "F1", "Accuracy", "MCC"], rows


def table_4_7():
    p = _benchmark()["prevalence"]
    rows = [[f"{100 * float(k):g}%", "Observed", f"{v['precision']['median']:.3f}", f"{v['mcc']['median']:.3f}"]
            for k, v in p["observed"].items()]
    rows += [[f"{100 * r['prevalence']:g}%", "Projected", f"{r['precision']:.3f}", f"{r['mcc']:.3f}"] for r in p["projected"]["monitoring stream"]]
    return ["Prevalence", "Basis", "Precision", "MCC"], rows


def table_4_8():
    tools = RESULTS / "case_study" / "tool_outputs"
    country = {n["company"]: n["country"] for path in read(tools / "disrupted_paths.json")["tier_4"] for n in path}
    rows = []
    for p in read(tools / "risk_assessment.json")["tier1_risk_profiles"]:
        if p["risk_level"] == "MEDIUM":
            counts = {int(k): str(v) for k, v in p["disrupted_counts_by_tier"].items()}
            rows.append([p["supplier"], country[p["supplier"]], str(Decimal(str(p["risk_score"])).quantize(Decimal("0.001"), ROUND_HALF_UP)),
                         *(counts[t] for t in (2, 3, 4))])
    return ["Tier-1 supplier", "Country", "Risk score", "Tier-2", "Tier-3", "Tier-4"], rows


def _analysis():
    return read(RESULTS / "scenario_scores" / "scenario_analysis.json")["models"]


def _decisions():
    return read(RESULTS / "scenario_scores" / "scenario_scores.json")["results"]


def _three(values):
    """One row over the three models."""
    return [x for m in MODELS for x in values(m)]


THREE = ["GPT-4o", "95% CI", "gpt-4.1", "95% CI", "gpt-5-mini", "95% CI"]


def table_5_4():
    a = _analysis()
    agents = {"dm": "Disruption Monitor", "kg": "KG Query", "risk": "Risk Manager", "csco": "CSCO"}

    def rate(agent):
        def cells(m):
            x = a[m]["agent"]["correct_on_input"][agent]
            return f"{x['rate']:.3f}", interval(*x["ci95"])
        return cells
    rows = [[label, *_three(rate(k))] for k, label in agents.items()]
    rows += [[f"{f.capitalize()} (runs)", *_three(lambda m, f=f: (str(a[m]["agent"]["dm_fields"][f]), ""))]
             for f in ("ongoing", "type", "scope", "countries", "industries", "companies")]
    return ["Agent or field", *THREE], rows


DECISIONS = {"alert": "Detection", "type": "Type", "scope": "Scope", "countries": "Countries",
             "industries": "Industries", "companies": "Companies", "paths": "Paths", "risk_level": "Risk level",
             "action": "Action"}


def table_5_5a():
    d = _decisions()["original/gpt-4o"]["mcc"]
    rows = []
    for k, label in DECISIONS.items():
        sets = "precision" in d[k]
        rows.append([label, *(f"{d[k][m]:.3f}" if sets else "–" for m in ("precision", "recall", "f1")),
                     "–" if sets else f"{d[k]['accuracy_mean']:.3f}"])
    return ["GPT-4o", "Precision", "Recall", "F1", "Accuracy"], rows


def table_5_5b():
    d = _decisions()

    def mcc(decision):
        def cells(m):
            x = d[f"original/{m}"]["mcc"][decision]
            return f"{x['mcc_mean']:.3f}", interval(x["bootstrap_mcc"]["lo"], x["bootstrap_mcc"]["hi"])
        return cells
    return ["MCC", *THREE], [[label, *_three(mcc(k))] for k, label in DECISIONS.items()]


def table_5_6():
    p = {m: _analysis()[m]["propagation"] for m in MODELS}
    rows = (("Analysis wrong", lambda x: x["dm_wrong"]),
            ("of which paths changed", lambda x: x["two_stage"]["paths_changed"]),
            ("of which paths and decisions changed", lambda x: x["two_stage"]["decisions_changed_after_paths_changed"]),
            ("Decisions wrong on reference paths", lambda x: x["two_stage"]["decisions_changed_with_reference_paths"]),
            ("Decisions wrong, total", lambda x: sum(x["decision_wrong_origin"].values())))
    return ["Runs of 150", "GPT-4o", "gpt-4.1", "gpt-5-mini"], [[label, *(str(f(p[m])) for m in MODELS)] for label, f in rows]


def table_5_7():
    a = _analysis()

    def rate(key):
        return lambda m: (f"{a[m]['system'][key]['rate']:.3f}", interval(*a[m]["system"][key]["ci95"]))

    def value(f):
        return lambda m: (f(a[m]), "")
    rows = [["Decisions correct", *_three(rate("decision_ok"))],
            ["Constrained success", *_three(rate("constrained"))],
            ["Runs over token budget", *_three(value(lambda x: str(x["system"]["violations"]["tokens"])))],
            ["of which decisions correct", *_three(value(lambda x: str(x["system"]["decision_ok_but_over_budget"])))],
            ["pass^5, decisions correct", *_three(value(lambda x: f"{x['repeatability']['decision_ok']['pass^k']['5']:.3f}"))],
            ["pass^5, constrained success",
             *_three(value(lambda x: f"{x['repeatability']['constrained']['pass^k']['5']:.3f}"))],
            ["Latency (s)", *_three(value(lambda x: f"{x['system']['latency_s']['mean']:.1f}"))],
            ["Tokens", *_three(value(lambda x: f"{x['system']['tokens']['mean']:,.0f}"))],
            ["Cost ($)", *_three(value(lambda x: f"{x['system']['cost_usd']['mean']:.3f}"))]]
    return ["", *THREE], rows


def table_5_8():
    c = read(RESULTS / "scenario_scores" / "scenario_analysis.json")["comparisons"]
    labels = {"dm_ok": "Analysis correct", "entities": "Entity sets correct", "decision_ok": "Decisions correct",
              "constrained": "Constrained success"}
    rows = [[label, *(x for m in MODELS[1:] for x in (f"{c[f'{m} - gpt-4o'][k]['diff']:+.3f}",
                                                     interval(*c[f"{m} - gpt-4o"][k]["ci95"])))] for k, label in labels.items()]
    return ["Difference from GPT-4o", "gpt-4.1", "95% CI", "gpt-5-mini", "95% CI"], rows


def table_5_9():
    d, a = _decisions()["original/gpt-4o"]["mcc"], _analysis()["gpt-4o"]
    agent, two, system, repeat = a["agent"]["correct_on_input"], a["propagation"]["two_stage"], a["system"], a["repeatability"]["decision_ok"]
    mcc = {k: d[k]["mcc_mean"] for k in DECISIONS}
    entities = [mcc[k] for k in ("countries", "industries", "companies")]
    return ["", "Against the scenario reference", "Protocol"], [
        ["Disruption Monitor", f"scope MCC {mcc['scope']:.3f}; type MCC {mcc['type']:.3f}; entity MCC "
                               f"{min(entities):.3f}–{max(entities):.3f}", f"exact in {agent['dm']['rate']:.3f} of runs"],
        ["Tool-using agents", f"path F1 {d['paths']['f1']:.3f} and MCC {mcc['paths']:.3f}; risk-level MCC {mcc['risk_level']:.3f}",
         f"correct on own input in {agent['kg']['rate']:.3f} and {agent['risk']['rate']:.3f} of runs"],
        ["CSCO", f"action MCC {mcc['action']:.3f}", f"correct on own input in {agent['csco']['rate']:.3f} of runs"],
        ["Hand-offs", "not measured", f"{a['interaction']['hvr_all_valid']} of {a['interaction']['n']} runs valid; "
                                      f"{two['dm_wrong'] - two['paths_changed']} of {two['dm_wrong']} analysis errors change no path"],
        ["End to end", "not defined", f"decisions correct {system['decision_ok']['rate']:.3f}; within budget "
                                      f"{system['constrained']['rate']:.3f}; {system['decision_ok_but_over_budget']} runs over the "
                                      "token budget decide correctly"],
        ["Repetition", "one score per agent", f"pass^5 {repeat['pass^k']['5']:.3f}; {len(repeat['never'])} scenarios never and "
                                              f"{len(repeat['varying'])} sometimes decided correctly"]]


TABLES = {
    3: {"Table 3.1": table_3_1, "Table 3.2": table_3_2, "Table 3.3": table_3_3, "Table 3.4": table_3_4, "Section 3.4.2, second set of runs": second_set},
    4: {"Table 4.4": table_4_4, "Table 4.5": table_4_5, "Table 4.6": table_4_6, "Table 4.7": table_4_7, "Table 4.8": table_4_8},
    5: {"Table 5.4": table_5_4, "Table 5.5 (a)": table_5_5a, "Table 5.5 (b)": table_5_5b, "Table 5.6": table_5_6,
        "Table 5.7": table_5_7, "Table 5.8": table_5_8, "Table 5.9": table_5_9},
}


def show(title, header, rows):
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    print(f"\n{title}")
    for r in [header, ["-" * w for w in widths], *rows]:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chapter", type=int, choices=TABLES)
    chapter = parser.parse_args().chapter
    for number, tables in TABLES.items():
        if chapter in (None, number):
            for title, table in tables.items():
                show(title, *table())


if __name__ == "__main__":
    main()
