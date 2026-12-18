#!/usr/bin/env python3
"""
Chapter 4 case study (Section 4.5): the Russia-Ukraine war article run for Mercedes-Benz Group AG through the pipeline
with all seven agents.

    python -m scripts.run_case_study article     fetch the archived input article and check it against its hash
    python -m scripts.run_case_study run         one run; repeated only after an API or database error

Input. The article is the Encyclopaedia Britannica entry "Russia-Ukraine War"
(https://www.britannica.com/event/2022-Russian-invasion-of-Ukraine), taken from the Internet Archive capture of
12 June 2025, 13:31:24 UTC. The text passed to the crew is the entry's title, section headings and body paragraphs, in
page order. The article is under copyright and is not redistributed; article_source.json holds its address and hashes.

Configuration. OPENAI_MODEL_NAME is gpt-4o, no temperature is sent by the crew, and the graph must hold 6,318 nodes and
22,862 relationships (dataset/supply_network.csv). The crew runs its six tasks (Disruption Monitor, Knowledge Graph
Query, Product Search, Risk Manager, CSCO, Alternative Sourcing); the Network Visualizer is then executed on the crew's
outputs and calls no model.

Every API call is recorded with the served model; the run stops if a served model differs from the snapshot expected
for the requested model.

Output: evaluation/results/case_study/ (run.json, agent_outputs/, tool_outputs/); working files in logs/case_study/.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=True)
for _var in ("MODEL", "MODEL_NAME", "OPENAI_MODEL_NAME"):
    os.environ.pop(_var, None)
os.environ["OPENAI_MODEL_NAME"] = "gpt-4o"
os.environ["DISABLE_PRODUCT_AGENTS"] = "0"
os.environ["CREWAI_STORAGE_DIR"] = "supply_chain_case_study"
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

RUN_ID = "CASE_RU_UA_MERC"
COMPANY = "Mercedes-Benz Group AG"
OUT = ROOT / "evaluation" / "results" / "case_study"
ARTICLE = OUT / "article.txt"  # not distributed
SOURCE = OUT / "article_source.json"
LOGS = ROOT / "logs" / "case_study"
TEMP_KG = ROOT / "output" / "temp" / "kg_payloads"

SOURCE_URL = "https://www.britannica.com/event/2022-Russian-invasion-of-Ukraine"
CAPTURE = "20250612133124"
ARCHIVE_URL = f"https://web.archive.org/web/{CAPTURE}id_/{SOURCE_URL}"

ENVIRONMENT = {"crewai": "1.9.3", "openai": "1.83.0", "neo4j": "6.1.0"}  # requirements_pipeline.txt
GRAPH_SIZE = {"nodes": 6318, "relationships": 22862}
SNAPSHOTS = {  # ENVIRONMENT.md
    "gpt-4o": "gpt-4o-2024-08-06",
    "gpt-4o-2024-08-06": "gpt-4o-2024-08-06",
    "text-embedding-3-small": "text-embedding-3-small",
}
# OpenAI list prices, USD per million tokens: input, cached input, output.
PRICES = {"gpt-4o-2024-08-06": (2.50, 1.25, 10.00), "text-embedding-3-small": (0.02, 0.02, 0.0)}
MAX_USD = 3.00
MAX_ATTEMPTS = 5
BACKOFF = (60, 120, 240, 480)
EXIT_DONE, EXIT_TRANSIENT, EXIT_STOP = 0, 75, 77

TASK_KEYS = {
    "analyze_disruptions_task": "1_disruption_monitor",
    "kg_query_task": "2_kg_query",
    "product_search_task": "3_product_search",
    "risk_manager_task": "4_risk_manager",
    "decision_making_task": "5_csco",
    "sourcing_task": "6_alternative_sourcing",
}


# ---------------------------------------------------------------------------------------------------- article

class _ArticleText(HTMLParser):
    """Title (h1), section headings (h2.h1, h2.h2) and body paragraphs (p.topic-paragraph), in page order."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self._buf, self._tag, self._depth = [], [], None, 0

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class") or ""
        if self._tag:
            if tag == self._tag:
                self._depth += 1
            return
        if (tag == "h1") or (tag == "h2" and cls in ("h1", "h2")) or (tag == "p" and "topic-paragraph" in cls.split()):
            self._tag, self._depth, self._buf = tag, 1, []

    def handle_endtag(self, tag):
        if self._tag and tag == self._tag:
            self._depth -= 1
            if self._depth == 0:
                text = " ".join("".join(self._buf).split())
                if text:
                    self.blocks.append(text)
                self._tag = None

    def handle_data(self, data):
        if self._tag:
            self._buf.append(data)


def cmd_article(_args):
    """Fetch the archived capture, extract the article text and check it against article_source.json."""
    request = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "Mozilla/5.0 (case-study reproduction)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read()
    html = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    parser = _ArticleText()
    parser.feed(html.decode("utf-8", errors="replace"))
    text = "\n\n".join(parser.blocks)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    expected = json.loads(SOURCE.read_text())["article_sha256"]
    if digest != expected:
        raise SystemExit(f"The extracted text (sha256 {digest}) differs from article_source.json ({expected}).")
    ARTICLE.write_text(text, encoding="utf-8")
    print(f"Wrote {ARTICLE.relative_to(ROOT)}: {len(text.split())} words")


def load_article():
    if not ARTICLE.exists():
        raise SystemExit("No article; run the `article` command first.")
    text = ARTICLE.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != json.loads(SOURCE.read_text())["article_sha256"]:
        raise SystemExit("article.txt does not match article_source.json")
    return text


# ---------------------------------------------------------------------------------------------------- checks

def check_environment():
    import crewai
    import neo4j
    import openai
    found = {"python": sys.version.split()[0], "platform": platform.platform(), "crewai": crewai.__version__,
             "openai": openai.__version__, "neo4j": neo4j.__version__}
    wrong = {k: found[k] for k, v in ENVIRONMENT.items() if found[k] != v}
    if wrong:
        raise SystemExit(f"Environment differs from requirements_pipeline.txt: {wrong}")
    return found


def graph_state():
    """Counts read with the driver directly, so that no pipeline module (and no embedding call) is involved."""
    from neo4j import GraphDatabase
    uri, user, pwd = os.environ["NEO4J_URI"], os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]
    db = os.environ.get("NEO4J_DATABASE", "neo4j")
    with GraphDatabase.driver(uri, auth=(user, pwd)) as driver, driver.session(database=db) as s:
        out = {
            "nodes": s.run("MATCH (n) RETURN count(n) AS c").single()["c"],
            "relationships": s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"],
            "company_nodes": s.run("MATCH (c:Company) RETURN count(c) AS c").single()["c"],
            "companies_to_embed": s.run(
                "MATCH (c:Company) WHERE c.embedding IS NULL AND c.unstructured_data IS NOT NULL "
                "RETURN count(c) AS c").single()["c"],
            "monitored_company_present": s.run(
                "MATCH (c:Company {name: $n}) RETURN count(c) AS c", n=COMPANY).single()["c"] == 1,
            "vector_index": [r["name"] for r in s.run("SHOW INDEXES YIELD name, type WHERE type = 'VECTOR' RETURN name")],
        }
    return out


# ---------------------------------------------------------------------------------------------------- logging

class SnapshotMismatch(BaseException):
    """Raised from the call log; a BaseException so that no agent or tool handler can absorb it."""


class BudgetStop(BaseException):
    pass


CALLS: list = []
TOOL_CALLS: list = []
API_ERRORS: list = []
GRAPH_ERRORS: list = []


def usd(calls):
    total, unpriced = 0.0, set()
    for c in calls:
        price = PRICES.get(c.get("served_model"))
        if not price:
            unpriced.add(c.get("served_model"))
            continue
        pin, cached, pout = c.get("prompt_tokens") or 0, c.get("cached_tokens") or 0, c.get("completion_tokens") or 0
        total += ((pin - cached) * price[0] + cached * price[1] + pout * price[2]) / 1_000_000
    return round(total, 6), sorted(m for m in unpriced if m)


def cost(calls):
    total, unpriced = usd(calls)
    return {"calls": len(calls),
            "by_served_model": {m: sum(1 for c in calls if c.get("served_model") == m)
                                for m in sorted({c.get("served_model") or "none" for c in calls})},
            "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
            "cached_tokens": sum(c.get("cached_tokens") or 0 for c in calls),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
            "usd": total, "unpriced_models": unpriced}


def install_call_log(attempt_dir, caller):
    calls_file = attempt_dir / "calls.jsonl"

    def record(api, kwargs, response):
        usage = getattr(response, "usage", None)
        prompt = (getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", None)) if usage else None
        completion = (getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", None)) if usage else None
        pdet = (getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)) if usage else None
        choices = getattr(response, "choices", None)
        finish = getattr(choices[0], "finish_reason", None) if choices else None
        served = getattr(response, "model", None)
        messages = kwargs.get("messages") or kwargs.get("input")
        entry = {
            "n": len(CALLS) + 1, "api": api,
            "caller": "embeddings" if api == "embeddings" else caller(messages, kwargs.get("instructions")),
            "requested_model": kwargs.get("model"),
            "temperature": kwargs.get("temperature", "not sent (API default)"),
            "served_model": served, "prompt_tokens": prompt,
            "cached_tokens": (getattr(pdet, "cached_tokens", 0) or 0) if pdet else 0,
            "completion_tokens": completion, "finish_reason": finish,
            "truncated": finish in ("length", "max_output_tokens"),
            "tool_calls": [t.function.name for t in (getattr(choices[0].message, "tool_calls", None) or [])]
            if choices and getattr(choices[0], "message", None) else [],
            "time": datetime.now().isoformat(timespec="seconds"),
        }
        CALLS.append(entry)
        with calls_file.open("a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        expected = SNAPSHOTS.get(kwargs.get("model"))
        if not served or served != expected:
            raise SnapshotMismatch(f"served {served} for {kwargs.get('model')}; expected {expected}")
        spent, _ = usd(CALLS)
        if spent > MAX_USD:
            raise BudgetStop(f"spent ${spent} > ${MAX_USD}")

    def wrap(cls, api, is_async):
        original = cls.create

        def failed(kwargs, exc):
            API_ERRORS.append({"api": api, "model": kwargs.get("model"), "time": datetime.now().isoformat(timespec="seconds"),
                               "error": f"{type(exc).__module__}.{type(exc).__name__}: {exc}"[:500]})

        if is_async:
            async def create(self, *args, **kwargs):
                try:
                    response = await original(self, *args, **kwargs)
                except Exception as exc:
                    failed(kwargs, exc)
                    raise
                record(api, kwargs, response)
                return response
        else:
            def create(self, *args, **kwargs):
                try:
                    response = original(self, *args, **kwargs)
                except Exception as exc:
                    failed(kwargs, exc)
                    raise
                record(api, kwargs, response)
                return response
        cls.create = create

    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings
    from openai.resources.responses import AsyncResponses, Responses
    wrap(Completions, "chat.completions", False)
    wrap(AsyncCompletions, "chat.completions", True)
    wrap(Responses, "responses", False)
    wrap(AsyncResponses, "responses", True)
    wrap(Embeddings, "embeddings", False)
    wrap(AsyncEmbeddings, "embeddings", True)


def install_tool_log(attempt_dir):
    from tools.crewai_tool_wrapper import CrewAIToolWrapper
    original = CrewAIToolWrapper._run
    tools_file = attempt_dir / "tool_calls.jsonl"

    def _run(self, *args, **kwargs):
        started = datetime.now().isoformat(timespec="seconds")
        try:
            out = original(self, *args, **kwargs)
            error = None
        except Exception as exc:
            out, error = None, f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry = {"n": len(TOOL_CALLS) + 1, "tool": self.name, "args": list(args), "kwargs": kwargs,
                     "started": started, "finished": datetime.now().isoformat(timespec="seconds"),
                     "error": error, "output": out}
            TOOL_CALLS.append(entry)
            with tools_file.open("a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return out

    CrewAIToolWrapper._run = _run


def install_graph_watch():
    from langchain_community.graphs import Neo4jGraph
    original = Neo4jGraph.query

    def query(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except Exception as exc:
            GRAPH_ERRORS.append(f"{type(exc).__module__}.{type(exc).__name__}: {exc}"[:500])
            raise
    Neo4jGraph.query = query


def classify(exc):
    if isinstance(exc, (SnapshotMismatch, BudgetStop, SystemExit)):
        return "stop"
    chain, seen, e = [], set(), exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        chain.append(e)
        e = e.__cause__ or e.__context__
    text = " ".join(f"{type(x).__module__}.{type(x).__name__}: {x}" for x in chain)
    if "insufficient_quota" in text:
        return "stop"
    import httpx
    import openai
    from neo4j import exceptions as neo
    for x in chain:
        if isinstance(x, (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError)):
            return "stop"
        if isinstance(x, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                          openai.InternalServerError, httpx.TransportError, ConnectionError, TimeoutError,
                          neo.ServiceUnavailable, neo.SessionExpired, neo.TransientError)):
            return "transient"
    markers = ("Error code: 429", "Error code: 500", "Error code: 502", "Error code: 503", "Error code: 504",
               "Connection error", "Request timed out", "ServiceUnavailable", "SessionExpired")
    return "transient" if any(m in text for m in markers) else None


# ---------------------------------------------------------------------------------------------------- one run

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def cmd_one(args):
    folder = LOGS / f"attempt_{args.attempt}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    text = load_article()
    environment = check_environment()
    graph = graph_state()
    if (graph["nodes"], graph["relationships"]) != (GRAPH_SIZE["nodes"], GRAPH_SIZE["relationships"]):
        raise SystemExit(f"Graph has {graph['nodes']} nodes and {graph['relationships']} relationships; "
                         f"expected {GRAPH_SIZE}")

    import scripts.pipeline_runner as base
    install_call_log(folder, base.caller)
    install_graph_watch()
    install_tool_log(folder)

    started = datetime.now()
    record = {"run_id": RUN_ID, "monitored_company": COMPANY, "model": "gpt-4o",
              "expected_snapshot": SNAPSHOTS["gpt-4o"], "started": started.isoformat(timespec="seconds")}
    outputs = {}
    try:
        for leftover in TEMP_KG.glob(f"{RUN_ID}_*"):
            leftover.unlink()
        from crew import SupplyChainCrew
        crew_definition = SupplyChainCrew(company_name=COMPANY)
        crew = crew_definition.crew()
        t0 = time.time()
        crew.kickoff(inputs={"extracted_text": text, "company_name": COMPANY, "scenario_id": RUN_ID})
        record["crew_runtime_seconds"] = round(time.time() - t0, 1)
        if GRAPH_ERRORS:
            raise ConnectionError("graph query failed during the run: " + GRAPH_ERRORS[0])
        for task in crew.tasks:
            outputs[TASK_KEYS.get(task.name, task.name)] = (getattr(task.output, "raw", None),
                                                            base.extract_dict(task.output) if task.output else None)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - every outcome is recorded
        kind = classify(exc)
        record.update({"status": "stopped", "kind": kind or "pipeline_error", "error": f"{type(exc).__name__}: {exc}"[:3000],
                       "traceback": traceback.format_exc(), "api_errors": API_ERRORS, "graph_errors": GRAPH_ERRORS,
                       "cost": cost(CALLS), "finished": datetime.now().isoformat(timespec="seconds")})
        write_json(folder / "stopped.json", record)
        print(f"STOPPED ({record['kind']}): {exc}", flush=True)
        sys.exit(EXIT_TRANSIENT if kind == "transient" else EXIT_STOP)

    # Outputs of the path tool and the risk tool
    paths = {}
    meta_path, risk_path = TEMP_KG / f"{RUN_ID}_meta.json", TEMP_KG / f"{RUN_ID}_risk.json"
    if meta_path.exists():
        paths = json.loads(Path(json.loads(meta_path.read_text())["kg_payload_path"]).read_text())
        write_json(OUT / "tool_outputs" / "disrupted_paths.json", paths)
    if risk_path.exists():
        write_json(OUT / "tool_outputs" / "risk_assessment.json", json.loads(risk_path.read_text()))
    for key, (raw, parsed) in outputs.items():
        if parsed is not None:
            write_json(OUT / "agent_outputs" / f"{key}.json", parsed)
        else:
            (OUT / "agent_outputs").mkdir(parents=True, exist_ok=True)
            (OUT / "agent_outputs" / f"{key}.txt").write_text(str(raw), encoding="utf-8")

    # Network Visualizer on the crew's outputs; the drawing is written to the working folder
    from agents.visualization_agent import VisualizationAgent
    agent = VisualizationAgent(config=dict(crew_definition.agents_config["visualization_agent"]), tools=[], verbose=False)
    here = os.getcwd()
    os.chdir(folder)
    try:
        agent.execute({
            "product_details": outputs.get("3_product_search", (None, None))[1] or {},
            "kg_results": paths,
            "disruption_analysis": outputs.get("1_disruption_monitor", (None, None))[1] or {},
            "company_name": COMPANY,
        })
    finally:
        os.chdir(here)

    record.update({
        "finished": datetime.now().isoformat(timespec="seconds"),
        "runtime_seconds": round((datetime.now() - started).total_seconds(), 1),
        "served_models": sorted({c["served_model"] for c in CALLS}), "cost": cost(CALLS),
        "kg_chain_counts": {f"tier_{t}": len(paths.get(f"tier_{t}") or []) for t in range(1, 5)},
        "tasks": [t.name for t in crew.tasks], "agents": [a.role for a in crew.agents],
        "provenance": environment, "graph": graph,
    })
    write_json(OUT / "run.json", record)
    print(f"COMPLETED: {record['runtime_seconds']} s, ${record['cost']['usd']}, paths {record['kg_chain_counts']}", flush=True)
    sys.exit(EXIT_DONE)


# ---------------------------------------------------------------------------------------------------- orchestration

def cmd_run(_args):
    if (OUT / "run.json").exists():
        raise SystemExit(f"{OUT / 'run.json'} exists; move it away to run the case study again.")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        code = subprocess.run([sys.executable, "-m", "scripts.run_case_study", "one", "--attempt", str(attempt)],
                              cwd=ROOT).returncode
        if code == EXIT_DONE:
            return
        if code != EXIT_TRANSIENT or attempt == MAX_ATTEMPTS:
            raise SystemExit(f"Stopped (exit code {code}); see {LOGS / f'attempt_{attempt}'}")
        wait = BACKOFF[min(attempt - 1, len(BACKOFF) - 1)]
        print(f"API or database error; next attempt in {wait} s", flush=True)
        time.sleep(wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("article").set_defaults(run=cmd_article)
    commands.add_parser("run").set_defaults(run=cmd_run)
    one = commands.add_parser("one")
    one.add_argument("--attempt", type=int, default=1)
    one.set_defaults(run=cmd_one)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
