"""Extraction with other prompts and other models on the 17 documents, three runs each (Section 3.4.2, Table 3.4).

    python chapter3/run_comparison.py --max-usd 40 [--configurations few_shot o3-mini ...] [--workers 4]

Configurations
  framework_prompt  the prompt of the framework (Appendix A.1) on gpt-4o-2024-08-06, temperature 0.7
  few_shot          the same prompt with two annotated documents added as demonstrations, drawn at random with a fixed
                    seed; the two documents are excluded from the scores of Table 3.4
  reworded          the same prompt with its instructions reworded; ontology, output format and examples unchanged
  gpt-4             the framework prompt on gpt-4-0613, temperature 0.7
  o3-mini           the framework prompt on o3-mini-2025-01-31 (the model accepts only its default sampling settings)
  gpt-5.5           the framework prompt on gpt-5.5-2026-04-23 (the model accepts only its default sampling settings)

Reads chapter3/documents and chapter3/prompts and writes chapter3/comparison_runs/<configuration>/run_<k>/<document>.txt
in the format of the stored runs. A saved output is not requested again, and API errors are retried with backoff. Needs
an OpenAI API key in .env.
"""
import argparse
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[1]

DOCUMENTS = REPO / "chapter3" / "documents"
PROMPTS = REPO / "chapter3" / "prompts"
OUT = REPO / "chapter3" / "comparison_runs"
RUNS, SEED = 3, 20261014
CONFIGURATIONS = {  # model, prompt file, temperature (None: not sent)
    "framework_prompt": ("gpt-4o-2024-08-06", "extraction_prompt", 0.7),
    "few_shot": ("gpt-4o-2024-08-06", "extraction_prompt_few_shot", 0.7),
    "reworded": ("gpt-4o-2024-08-06", "extraction_prompt_reworded", 0.7),
    "gpt-4": ("gpt-4-0613", "extraction_prompt", 0.7),
    "o3-mini": ("o3-mini-2025-01-31", "extraction_prompt", None),
    "gpt-5.5": ("gpt-5.5-2026-04-23", "extraction_prompt", None),
}
PRICES = {"gpt-4o-2024-08-06": (2.50, 1.25, 10.00), "gpt-5.5-2026-04-23": (5.00, 0.50, 30.00),
          "gpt-4-0613": (30.00, 30.00, 60.00), "o3-mini-2025-01-31": (1.10, 0.55, 4.40)}  # USD per 1M: in, cached, out
LOCK = threading.Lock()
SPENT = [0.0]


def documents():
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(DOCUMENTS.glob("*.txt"))}


def demonstration_documents(docs):
    return sorted(random.Random(SEED).sample(sorted(docs), 2))


def cost(model, usage):
    cin, ccached, cout = PRICES[model]
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    return ((usage.prompt_tokens - cached) * cin + cached * ccached + usage.completion_tokens * cout) / 1e6


def call(client, name, run, doc, text, max_usd):
    from openai import APIConnectionError, APIStatusError, RateLimitError

    model, prompt_file, temperature = CONFIGURATIONS[name]
    path = OUT / name / f"run_{run}" / f"{doc}.txt"
    if path.exists():
        return
    prompt = (PROMPTS / f"{prompt_file}.txt").read_text(encoding="utf-8")
    kwargs = {"model": model, "messages": [{"role": "user", "content": prompt.replace("{text}", text)}]}
    if temperature is not None:
        kwargs["temperature"] = temperature
    errors, delay = 0, 30
    while True:
        with LOCK:
            if SPENT[0] >= max_usd:
                raise SystemExit(f"stopped at ${SPENT[0]:.2f}: the budget of ${max_usd} is reached")
        try:
            r = client.chat.completions.create(**kwargs)
            break
        except (RateLimitError, APIConnectionError, APIStatusError) as e:
            if isinstance(e, APIStatusError) and e.status_code < 500 and not isinstance(e, RateLimitError):
                raise
            errors += 1
            if errors > 8:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 600)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((r.choices[0].message.content or "").strip(), encoding="utf-8")
    with LOCK:
        SPENT[0] += cost(model, r.usage)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--configurations", nargs="+", choices=list(CONFIGURATIONS), default=list(CONFIGURATIONS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    from openai import OpenAI

    client = OpenAI(api_key=dotenv_values(REPO / ".env")["OPENAI_API_KEY"], max_retries=0, timeout=900)
    docs = documents()
    work = [(c, k, d) for c in args.configurations for k in range(1, RUNS + 1) for d in docs]
    with ThreadPoolExecutor(args.workers) as executor:
        for f in [executor.submit(call, client, c, k, d, docs[d], args.max_usd) for c, k, d in work]:
            f.result()
    saved = sum((OUT / c / f"run_{k}" / f"{d}.txt").exists() for c, k, d in work)
    print(f"{saved} of {len(work)} outputs saved; ${SPENT[0]:.2f} spent")


if __name__ == "__main__":
    main()
