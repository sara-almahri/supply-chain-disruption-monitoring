"""Entity disambiguation of Section 3.3.3 and its two baselines (Table 3.2).

    python chapter3/disambiguate.py string-matching     baseline; no model is called
    python chapter3/disambiguate.py tfidf               baseline; no model is called
    python chapter3/disambiguate.py llm                 GPT-4o, needs OPENAI_API_KEY in the environment or in .env

Each method groups the entities of chapter3/disambiguation/nodes.json, the output of one extraction run, into the
entities they denote, and writes chapter3/disambiguation/groupings/<method>.json.

  string-matching  an entity joins the first group whose representative has a SequenceMatcher ratio of at least 0.8
                   with it (lower case); the longest name of a group is its representative
  tfidf            TF-IDF vectors of the names, agglomerative clustering with average linkage at a cosine distance of
                   at most 0.2 (an average similarity of at least 0.8); the longest name is the representative
  llm              the entities are sent to GPT-4o in batches of 100 with chapter3/prompts/disambiguation_prompt.txt,
                   and the groups returned for different batches are joined when their representatives have the same
                   name (lower case)
"""
import argparse
import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "chapter3" / "disambiguation"
PROMPT = REPO / "chapter3" / "prompts" / "disambiguation_prompt.txt"
THRESHOLD = 0.8
BATCH = 100
DESCRIPTION = {"string-matching": "String-matching baseline (chapter3/disambiguate.py string-matching).",
               "tfidf": "TF-IDF baseline (chapter3/disambiguate.py tfidf).",
               "llm": "Groups returned by GPT-4o for batches of 100 entities (chapter3/disambiguate.py llm)."}


def load_nodes():
    return json.loads((FOLDER / "nodes.json").read_text(encoding="utf-8"))["nodes"]


def string_matching(nodes):
    groups = []
    for node in nodes:
        name = node["name"]
        for group in groups:
            if SequenceMatcher(None, name.lower().strip(), group["representative"].lower()).ratio() >= THRESHOLD:
                group["members"].append(node["index"])
                if len(name) > len(group["representative"]):
                    group["representative"] = name
                break
        else:
            groups.append({"representative": name, "members": [node["index"]]})
    return groups


def tfidf(nodes):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    names = [n["name"] for n in nodes]
    distance = 1 - cosine_similarity(TfidfVectorizer().fit_transform(names))
    labels = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=1 - THRESHOLD).fit_predict(distance)
    members = {}
    for node, label in zip(nodes, labels):
        members.setdefault(int(label), []).append(node["index"])
    return [{"representative": max((names[i] for i in m), key=len), "members": sorted(m)}
            for _, m in sorted(members.items())]


def llm(nodes):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(REPO / ".env")
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=600, max_retries=5)
    template = PROMPT.read_text(encoding="utf-8")
    groups = {}
    for start in range(0, len(nodes), BATCH):
        batch = [{"index": n["index"], "node": n["name"], "type": n["type"]} for n in nodes[start:start + BATCH]]
        response = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": template.replace("{nodes}", json.dumps(batch, indent=2))}])
        text = (response.choices[0].message.content or "").strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        try:
            clusters = json.loads(fenced.group(1) if fenced else text).get("clusters", [])
        except ValueError:
            print(f"batch {start // BATCH + 1}: the answer is not JSON and is skipped")
            clusters = []
        for cluster in clusters:
            representative = str(cluster.get("rep", "unknown")).strip()
            key = next((k for k in groups if k.lower() == representative.lower()), representative)
            groups.setdefault(key, set()).update(cluster.get("members", []))
        print(f"batch {start // BATCH + 1} of {-(-len(nodes) // BATCH)}", flush=True)
    return [{"representative": k, "members": sorted(v)} for k, v in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=("string-matching", "tfidf", "llm"))
    method = parser.parse_args().method
    groups = {"string-matching": string_matching, "tfidf": tfidf, "llm": llm}[method](load_nodes())
    target = FOLDER / "groupings" / f"{method.replace('-', '_')}.json"
    target.write_text(json.dumps({"description": DESCRIPTION[method], "groups": groups}, indent=1, ensure_ascii=False))
    print(f"Wrote {target.relative_to(REPO)}: {len(groups)} groups")


if __name__ == "__main__":
    main()
