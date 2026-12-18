"""Scores of the prompt variants and the other models (Section 3.4.2, Table 3.4).

    python chapter3/score_comparison.py

Scores the three runs of every configuration of run_comparison.py against the ground truth (chapter3/ground_truth):
precision, recall and F1 on distinct items pooled over documents (mean and population standard deviation over runs), and
MCC and F1 on the decisions of score_extraction.py, with 95% bootstrap intervals over documents. Each configuration is
compared with the framework prompt on the same documents by the difference in mean MCC and F1, with a paired bootstrap
over documents.

"comparison_documents" are the 15 documents other than the two used as demonstrations and are the basis of Table 3.4.
"all_documents" are the 17 documents; for the framework prompt they give the second set of runs of Section 3.4.2, which
has the prompt and model of the ten stored runs.

Writes chapter3/scores/comparison_scores.json. No model is called.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_comparison import CONFIGURATIONS, OUT, REPO  # noqa: E402
from score_extraction import (DEFAULT_BOOT, DEFAULT_SEED, NODE_TYPES, REL_TYPES, SCORES, STORED_RUNS,  # noqa: E402
                              doc_counts, load_ground_truth, load_runs, mcc_arrays, pooled_prf)

ROWS = ["NER overall"] + [f"NER {t}" for t in NODE_TYPES] + ["RE overall"] + [f"RE {t}" for t in REL_TYPES]


def counts_array(docs, gt, runs):
    """{row: run x doc x (tp, fp, fn, tn)}"""
    c = [[doc_counts(*gt[d], *run[d]) for d in docs] for run in runs]
    return {row: np.array([[[x[row].tp, x[row].fp, x[row].fn, x[row].tn] for x in run] for run in c], float)
            for row in ROWS}


def stats(a, idx):
    """Mean over runs of MCC and F1 pooled over the documents idx (with repeats)."""
    s = a[:, idx, :].sum(axis=1)
    tp, fp, fn, tn = s.T
    mcc = mcc_arrays(tp, fp, fn, tn)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return (float(np.nanmean(mcc)) if not np.all(np.isnan(mcc)) else math.nan,
            float(np.nanmean(f1)) if not np.all(np.isnan(f1)) else math.nan)


def interval(values):
    v = np.array([x for x in values if not math.isnan(x)])
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [math.nan, math.nan]


def evaluate(docs, gt, runs, base=None):
    a = counts_array(docs, gt, runs)
    b = counts_array(docs, gt, base) if base is not None else None
    rng = np.random.default_rng(DEFAULT_SEED)
    draws = [rng.integers(0, len(docs), len(docs)) for _ in range(DEFAULT_BOOT)]
    prf = pooled_prf(docs, gt, runs)
    out = {}
    for row in ROWS:
        point = stats(a[row], np.arange(len(docs)))
        boot = [stats(a[row], i) for i in draws]
        s = a[row].sum(axis=1)
        per_run = mcc_arrays(*s.T)
        res = {"pooled_prf": prf[row], "mcc": point[0],
               "mcc_sd": float(np.nanstd(per_run)) if not np.all(np.isnan(per_run)) else math.nan,
               "mcc_95": interval([x[0] for x in boot]),
               "f1_decisions": point[1], "f1_decisions_95": interval([x[1] for x in boot])}
        if b is not None:
            bp = stats(b[row], np.arange(len(docs)))
            diffs = [(x[0] - y[0], x[1] - y[1]) for x, y in zip(boot, (stats(b[row], i) for i in draws))]
            res["minus_framework_prompt"] = {"mcc": point[0] - bp[0], "mcc_95": interval([d[0] for d in diffs]),
                                             "f1": point[1] - bp[1], "f1_95": interval([d[1] for d in diffs])}
        out[row] = res
    return out


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    gt = load_ground_truth()
    demonstrations = json.loads((OUT / "demonstration_documents.json").read_text())
    sets = {"comparison_documents": [d for d in gt if d not in demonstrations], "all_documents": list(gt)}
    report = {"ground_truth": "chapter3/ground_truth", "demonstration_documents": demonstrations,
              "settings": {"bootstrap": f"{DEFAULT_BOOT} resamples over documents, seed {DEFAULT_SEED}, paired across "
                                        "configurations", "sd": "population, over runs"},
              "configurations": {}}
    for name in ("stored_runs", *CONFIGURATIONS):
        entry = report["configurations"][name] = {}
        if name in CONFIGURATIONS:
            entry.update(zip(("model", "prompt", "temperature"), CONFIGURATIONS[name]))
        for label, docs in sets.items():
            if name == "few_shot" and label == "all_documents":
                continue  # its prompt contains the two demonstration documents
            base = load_runs(OUT / "framework_prompt", docs) if name != "framework_prompt" else None
            entry[label] = evaluate(docs, gt, load_runs(STORED_RUNS if name == "stored_runs" else OUT / name, docs), base)
    path = SCORES / "comparison_scores.json"
    path.write_text(json.dumps(report, indent=1))
    print("Wrote", path.relative_to(REPO))
    for name, entry in report["configurations"].items():
        line = f"{name:17s}"
        for row in ("NER overall", "RE overall"):
            res = entry["comparison_documents"][row]
            f1 = res["pooled_prf"]["f1"]
            line += f"  {row}: F1 {f1['mean']:.3f}±{f1['sd']:.3f} MCC {res['mcc']:.3f}±{res['mcc_sd']:.3f}"
            if "minus_framework_prompt" in res:
                m = res["minus_framework_prompt"]
                line += f" ({m['mcc']:+.3f} [{m['mcc_95'][0]:+.3f}, {m['mcc_95'][1]:+.3f}])"
        print(line)


if __name__ == "__main__":
    main()
