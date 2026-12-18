"""Articles of the relevance benchmark: generation, fidelity check, confinement check and near-duplicate screen
(Section 4.4.1 and Appendix C.6).

    python -m evaluation.relevance_benchmark.generate --max-usd 40 [--items P-001 N4-029 ...] [--workers 6]

For each specification of specifications.json, the generator (gpt-4.1-2025-04-14, temperature 0.7) writes an article
from the facts of the specification (prompts/article_generator.md); it is not told the item type or the label. An
article that names a monitored firm, calls anything in it fictional or hypothetical, or, for an event confined to an
industry, says whether other industries were affected, fails without further reading. The checker
(gpt-5-mini-2025-08-07) reads every other article alone and extracts the fields on which the label depends
(prompts/fidelity_check.md); the ground-truth function is run on those fields. The article is accepted when that label
equals the label of the specification and, for an ongoing disruption, the extracted type equals the specified type and
the extracted countries include every specified country. An article on an event confined to an industry must also pass
the confinement check (prompts/confinement_check.md). A failing item is generated again at most twice; an item that
still fails is marked for the audit of Appendix C.6, which decides whether it is kept.

The near-duplicate screen then compares the accepted articles in item order, by the cosine of their word TF-IDF vectors
with inverse document frequencies fitted once on the accepted articles. An article above 0.90 to an earlier kept article
is generated again at most twice; each new article must pass the checks and the screen again, or the item is dropped.

Writes evaluation/relevance_benchmark/generated/<item>.json, a separate folder, so the articles of the benchmark are not
overwritten; an item already written is not generated again. Every call is recorded in generated/calls.jsonl. Needs an
OpenAI API key in the environment or in .env.
"""
import argparse
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

from evaluation.relevance_benchmark.ground_truth import compute
from evaluation.relevance_benchmark.specify import FOLDER, OUTSIDE_INDUSTRIES, SPECIFICATIONS
from offline import kg, names

OUT = FOLDER / "generated"
GENERATOR = "gpt-4.1-2025-04-14"
CHECKER = "gpt-5-mini-2025-08-07"
PRICES = {GENERATOR: (2.00, 0.50, 8.00), CHECKER: (0.25, 0.025, 2.00)}  # USD per million tokens: input, cached, output
GEN_PROMPT = (FOLDER / "prompts" / "article_generator.md").read_text()
CHECK_PROMPT = (FOLDER / "prompts" / "fidelity_check.md").read_text()
CONFINE_PROMPT = (FOLDER / "prompts" / "confinement_check.md").read_text()
FIRM_NAMES = re.compile(r"\b(BMW|Bayerische|Mercedes|Daimler|Tesla)\b", re.I)
FICTION = re.compile(r"\b(fictional|fictitious|hypothetical|imaginary)\b", re.I)
OTHER_INDUSTRIES = re.compile(r"\b(other|another)\s+(industr\w*|sectors?)\b", re.I)
EXTRA_GENERATIONS = 2
SIMILARITY = 0.90
EVENT = {  # (type, scope): what the generator is asked to report
    ("Geopolitical", "country"): "a geopolitical crisis, such as armed conflict, political unrest or broad sanctions",
    ("Geopolitical", "industries"): "a geopolitical measure or conflict aimed at one industry, such as sanctions on "
                                    "its firms or the seizure or blockade of its sites",
    ("Trade Policy", "country"): "a trade-policy measure across many goods, such as broad tariffs, import "
                                 "restrictions or an embargo",
    ("Trade Policy", "industries"): "a trade-policy measure on one industry's products, such as tariffs, import or "
                                    "export restrictions or an embargo",
    ("Natural Disaster", "country"): "a natural disaster, such as an earthquake, flood, hurricane or wildfire",
    ("Natural Disaster", "industries"): "a natural event that strikes one industry's own sites, such as a drought, "
                                        "flood, landslide or storm damaging its plants, mines, farms or other premises",
    ("Labour Strike", "country"): "a general strike across sectors",
    ("Labour Strike", "industries"): "a strike or walkout by one industry's workers",
    ("Economic Crisis", "country"): "an economic crisis, such as a recession, currency collapse, hyperinflation or "
                                    "financial crisis",
    ("Economic Crisis", "industries"): "a financial crisis within one industry, such as a debt crisis, a credit "
                                       "freeze or a collapse in prices or demand that hits its firms",
    ("Cyber Attack", "country"): "a cyber attack on national infrastructure, such as power, telecommunications, "
                                 "payments or ports",
    ("Cyber Attack", "industries"): "a cyber attack on one industry's firms, such as ransomware or an attack on "
                                    "their IT systems",
    ("Pandemic", "country"): "an epidemic with national health measures, such as lockdowns or closures",
    ("Pandemic", "industries"): "a disease outbreak among one industry's workforce or at its sites",
}
EU = {"Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Czechia", "Denmark", "Estonia", "Finland",
      "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta",
      "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia", "Spain", "Sweden"}
EU_EVENT = {  # replaces EVENT in an EU member state, where trade rules and sanctions are set by the EU
    ("Geopolitical", "country"): "a geopolitical crisis, such as political unrest, a government crisis or broad "
                                 "sanctions imposed by a country outside the European Union",
    ("Geopolitical", "industries"): "a geopolitical conflict aimed at one industry, such as sabotage of its sites "
                                    "attributed to a foreign state, or the occupation or blockade of its sites by "
                                    "protesters in a political dispute",
    ("Trade Policy", "country"): "a trade-policy measure across many goods imposed by a country outside the European "
                                 "Union on goods from {country}, such as broad tariffs, import restrictions or an embargo",
    ("Trade Policy", "industries"): "a trade-policy measure imposed by a country outside the European Union on one "
                                    "industry's products from {country}, such as tariffs, import restrictions or an "
                                    "embargo",
}
CONFINED = ("Describe no effect on any business outside the industry, including its suppliers, contractors, service "
            "and technology providers, logistics firms and other manufacturers; on public services such as hospitals "
            "or public transport; or on shared infrastructure such as public roads, railways, ports, airports, power, "
            "water or telecommunications, unless the industry itself operates it.")
INDUSTRIES = sorted(set(kg.load().industry.values()) | set(OUTSIDE_INDUSTRIES))


def confined(ind):
    others = ", ".join(i for i in INDUSTRIES if i != ind)
    return (f"{CONFINED} The {ind} industry is distinct from each of these industries, whose firms are outside it: "
            f"{others}. Describe no disruption of any of their firms.")
LOCK = threading.Lock()
SPENT = [0.0]


# -- prompts --------------------------------------------------------------------------------------------------------
def facts(spec):
    country = spec["display"]["countries"][0]
    company = spec["companies"][0] if spec["companies"] else None
    ind = spec["industries"][0] if spec["industries"] else None
    if spec["status"] == "none":
        who = f"{company}, a company in the {ind} industry in {country}" if company else \
            f"the {ind} industry in {country}"
        return [f"The article reports {spec['topic']} concerning {who}.",
                "Nothing in the article is a disruption: no strike, shortage, outage, closure, sanction, tariff, "
                "disaster, insolvency, disease outbreak or cyber incident, and no warning or forecast of one."]
    if spec["type"] == "Company Bankruptcy":
        subject = f"a company in the {ind} industry in {country}, which you name" if spec.get("invented_company") \
            else f"{company}, a company in the {ind} industry in {country}"
        out = [f"The insolvency of {subject} (bankruptcy, administration or liquidation). The article reports its "
               f"effects on the company's own operations. Mention no other industry. {confined(ind)}"]
    else:
        events = EU_EVENT if country in EU and (spec["type"], spec["scope"]) in EU_EVENT else EVENT
        event = events[spec["type"], spec["scope"]].replace("one industry", f"the {ind} industry", 1)
        event = event.format(country=country) if "{country}" in event else f"{event}, in {country}"
        if spec["scope"] == "industries":
            out = [f"{event[0].upper()}{event[1:]}. Choose a specific, plausible event of this kind. Report its "
                   f"effects on that industry's own firms, sites and workers. Mention no other industry, and do not "
                   f"say whether other industries or sectors were affected. {confined(ind)}"]
        else:
            out = [f"{event[0].upper()}{event[1:]}. Choose a specific, plausible event of this kind that affects "
                   f"economic activity across {country}, not one industry alone."]
    if company and spec["type"] != "Company Bankruptcy":
        out.append(f"{company} is among the companies affected.")
    if spec["status"] == "ongoing":
        out.append("The event is still under way at the time of writing; the article reports its current effects.")
    elif spec["status"] == "over":
        out.append("The event ended in recent days; the article reports how it was resolved and that the affected "
                   "operations have resumed. Nothing remains disrupted: report no remaining shortage, delay, backlog, "
                   "closure or restriction.")
    else:
        year = historical_year(spec)
        out.append(f"The article looks back on the event, which happened in {year}, and reports nothing disrupted "
                   f"now. The event may be real or invented but must be plausible for {country} in {year}.")
    return out


def historical_year(spec):
    """2021 when a real company is named (five years before generation, and the year most likely to postdate its
    founding); otherwise 2016 to 2021, fixed by the item id."""
    if spec["companies"]:
        return 2021
    return 2016 + int(hashlib.sha256(spec["item_id"].encode()).hexdigest(), 16) % 6


def generator_prompt(spec):
    if spec.get("invented_company"):
        rule = "The insolvent company is fictional: give it a realistic name. Name no other real company."
    elif spec["companies"]:
        rule = (f"Write the name {spec['companies'][0]} exactly as given at least once. Name no other real company; "
                f"any other company you need must be fictional.")
    else:
        rule = "Name no real company; any company you need must be fictional."
    return GEN_PROMPT.format(length_words=spec["length_words"], style=spec["style"],
                             facts="\n".join(f"- {f}" for f in facts(spec)), company_rule=rule)


# -- API ------------------------------------------------------------------------------------------------------------
def cost(model, usage):
    cin, ccached, cout = PRICES[model]
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    return ((usage.prompt_tokens - cached) * cin + cached * ccached + usage.completion_tokens * cout) / 1e6


def call(client, log, max_usd, item_id, role, model, prompt, **kw):
    delay = 30
    for attempt in range(1, 10):
        with LOCK:
            if SPENT[0] >= max_usd:
                raise SystemExit(f"stopped at ${SPENT[0]:.2f}: the budget of ${max_usd} is reached")
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], **kw)
        except (RateLimitError, APIConnectionError, APIStatusError) as e:
            if isinstance(e, APIStatusError) and e.status_code < 500 and not isinstance(e, RateLimitError):
                raise
            with LOCK, log.open("a") as f:
                f.write(json.dumps({"item_id": item_id, "role": role, "model": model, "api_error": repr(e)[:300],
                                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
            time.sleep(delay)
            delay = min(delay * 2, 600)
            continue
        usd = cost(model, r.usage)
        rec = {"item_id": item_id, "role": role, "model": model, "served_model": r.model,
               "finish_reason": r.choices[0].finish_reason, "usage": r.usage.model_dump(), "usd": round(usd, 6),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with LOCK:
            SPENT[0] += usd
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return r.choices[0].message.content or "", rec
    raise RuntimeError(f"{item_id} {role}: nine API errors in a row")


# -- fidelity -------------------------------------------------------------------------------------------------------
def extracted_spec(parsed):
    lists = {k: [str(x) for x in parsed.get(k) or [] if str(x).strip()] for k in ("countries", "industries",
                                                                                   "companies")}
    return {"ongoing_disruption": parsed.get("ongoing_disruption") is True, "type": str(parsed.get("type")),
            "scope": parsed.get("scope") if parsed.get("scope") in ("country", "industries") else "country", **lists}


def json_call(ctx, spec, role, prompt, key):
    client, log, max_usd, *_ = ctx
    for _ in range(3):
        text, rec = call(client, log, max_usd, spec["item_id"], role, CHECKER, prompt,
                         response_format={"type": "json_object"}, reasoning_effort="medium")
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and key in parsed:
                return parsed, rec
        except json.JSONDecodeError:
            pass
    return None, rec


def confinement(ctx, spec, article):
    """Effects outside the industry that the checker finds in an article on an industry-confined event."""
    prompt = CONFINE_PROMPT.replace("{industries}", ", ".join(INDUSTRIES)).replace("{industry}", spec["industries"][0]) \
        .replace("{country}", spec["display"]["countries"][0]).replace("{article}", article)
    parsed, rec = json_call(ctx, spec, "confinement", prompt, "effects_outside")
    effects = None if parsed is None else [e for e in parsed["effects_outside"] if isinstance(e, dict)]
    return effects, rec


def fidelity(ctx, spec, label, article):
    """The checker's reading of the article, and whether it agrees with the specification."""
    if FIRM_NAMES.search(article):
        return {"accepted": False, "reason": "names a monitored firm"}
    if FICTION.search(article):
        return {"accepted": False, "reason": "calls something fictional or hypothetical"}
    if spec["status"] != "none" and spec["scope"] == "industries" and OTHER_INDUSTRIES.search(article):
        return {"accepted": False, "reason": "says whether other industries were affected"}
    client, log, max_usd, net, resolver = ctx
    for tries in range(1, 4):
        text, rec = call(client, log, max_usd, spec["item_id"], "checker", CHECKER,
                         CHECK_PROMPT.replace("{article}", article), response_format={"type": "json_object"},
                         reasoning_effort="medium")
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "ongoing_disruption" in parsed:
                break
        except json.JSONDecodeError:
            pass
    else:
        return {"accepted": False, "reason": "checker returned no valid JSON in three calls", "raw": text}
    ext = extracted_spec(parsed)
    gt = compute(net, resolver, dict(spec, **ext))
    got = bool(gt["scenario_metadata"]["label"])
    reasons = []
    if got != label:
        reasons.append(f"label {got} from the extracted fields, {label} specified")
    if spec["ongoing_disruption"]:
        if not ext["ongoing_disruption"]:
            reasons.append("not read as ongoing")
        if ext["type"] != spec["type"]:
            reasons.append(f"type {ext['type']!r}, {spec['type']!r} specified")
        found = {resolver.country(c) for c in ext["countries"]}
        if missing := [c for c in spec["countries"] if c not in found]:
            reasons.append(f"countries miss {missing}")
    out = {"extracted": parsed, "extracted_label": got, "checker_call": rec}
    if spec["ongoing_disruption"] and spec["scope"] == "industries" and not reasons:
        effects, out["confinement_call"] = confinement(ctx, spec, article)
        out["effects_outside"] = effects
        if effects is None:
            reasons.append("confinement check returned no valid JSON in three calls")
        elif effects:
            reasons.append(f"{len(effects)} effects outside the industry")
    return {"accepted": not reasons, "reason": "; ".join(reasons) or None, **out}


def generate(ctx, spec):
    client, log, max_usd, *_ = ctx
    prompt = generator_prompt(spec)
    text, rec = call(client, log, max_usd, spec["item_id"], "generator", GENERATOR, prompt, temperature=0.7,
                     max_tokens=1500)
    return {"prompt": prompt, "article": text.strip(), "generator_call": rec}


def first_pass(ctx, spec, label):
    path = OUT / f"{spec['item_id']}.json"
    if path.exists():
        return
    attempts = []
    for _ in range(1 + EXTRA_GENERATIONS):
        a = generate(ctx, spec)
        a["fidelity"] = fidelity(ctx, spec, label, a["article"])
        attempts.append(a)
        if a["fidelity"]["accepted"]:
            break
    ok = attempts[-1]["fidelity"]["accepted"]
    path.write_text(json.dumps({"item_id": spec["item_id"], "item_type": spec["item_type"], "label": label,
                                "status": "accepted" if ok else "to_audit", "article": attempts[-1]["article"],
                                "regenerations": len(attempts) - 1, "attempts": attempts}, indent=1, ensure_ascii=False))


# -- near duplicates ------------------------------------------------------------------------------------------------
def tokens(text):
    return re.findall(r"[^\W_]{2,}", text.lower())


def fit_idf(texts):
    n = len(texts)
    df = Counter(t for x in texts for t in set(tokens(x)))
    return {t: math.log((1 + n) / (1 + k)) + 1 for t, k in df.items()}, math.log(1 + n) + 1


def vector(text, idf):
    weights, unseen = idf
    v = {t: c * weights.get(t, unseen) for t, c in Counter(tokens(text)).items()}
    norm = math.sqrt(sum(w * w for w in v.values()))
    return {t: w / norm for t, w in v.items()} if norm else {}


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def screen(ctx, labels, specs):
    """Near-duplicate screen over the accepted articles, in item order."""
    records = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem in specs}
    accepted = [i for i in sorted(records) if records[i]["status"] == "accepted"]
    idf = fit_idf([records[i]["article"] for i in accepted])
    kept = []
    for item_id in accepted:
        rec = records[item_id]
        tries, regenerations, article = [], 0, rec["article"]
        while True:
            if article is not None:
                top = max((cosine(vector(article, idf), u) for u in kept), default=0.0)
                tries.append({"article": article, "max_similarity": round(top, 4)})
                if top <= SIMILARITY:
                    break
            if regenerations == EXTRA_GENERATIONS:
                article = None
                break
            regenerations += 1
            a = generate(ctx, specs[item_id])
            a["fidelity"] = fidelity(ctx, specs[item_id], labels[item_id], a["article"])
            tries.append({"replacement": a})
            article = a["article"] if a["fidelity"]["accepted"] else None
        rec["screen"] = {"tries": tries, "similarity_regenerations": regenerations}
        if article is None:
            rec["status"], rec["article"] = "dropped_duplicate", None
        else:
            rec["article"] = article
            kept.append(vector(article, idf))
        (OUT / f"{item_id}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--items", nargs="*", help="item identifiers; all 1,120 specifications by default")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    load_dotenv(FOLDER.parents[1] / ".env")
    specs = {s["item_id"]: s for s in json.loads(SPECIFICATIONS.read_text())["items"]
             if not args.items or s["item_id"] in args.items}
    net = kg.load()
    resolver = names.Resolver(net)
    labels = {i: bool(compute(net, resolver, s)["scenario_metadata"]["label"]) for i, s in specs.items()}
    OUT.mkdir(exist_ok=True)
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=600)
    ctx = (client, OUT / "calls.jsonl", args.max_usd, net, resolver)
    with ThreadPoolExecutor(args.workers) as executor:
        for f in [executor.submit(first_pass, ctx, specs[i], labels[i]) for i in sorted(specs)]:
            f.result()
    screen(ctx, labels, specs)
    statuses = Counter(json.loads((OUT / f"{i}.json").read_text())["status"] for i in specs)
    print(dict(statuses), f"${SPENT[0]:.2f} spent")


if __name__ == "__main__":
    main()
