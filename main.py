"""One run of the pipeline on a news article.

    python main.py                                    the first scenario of Chapter 5, for its monitored company
    python main.py --article article.txt --company "Mercedes-Benz Group AG"
    python main.py --all-agents                       also the Product Search and Alternative Sourcing Agents

Needs an OpenAI API key in .env and the supply network in Neo4j (scripts/load_network.py). The answer of every agent is
printed and saved in output/.
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--article", type=Path, help="text file with the news article")
    parser.add_argument("--company", help="monitored company, by its name in the supply network")
    parser.add_argument("--all-agents", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    os.environ.setdefault("OPENAI_MODEL_NAME", "gpt-4o")
    os.environ["DISABLE_PRODUCT_AGENTS"] = "0" if args.all_agents else "1"
    from crew import SupplyChainCrew, load_company_config

    if args.article:
        text = args.article.read_text(encoding="utf-8")
        company = args.company or load_company_config()["name"]
    else:
        scenario = json.loads((ROOT / "evaluation" / "scenarios" / "scenarios.json").read_text())[0]
        text, company = scenario["news_article"], args.company or scenario["monitored_company"]

    crew = SupplyChainCrew(company_name=company).crew()
    crew.kickoff(inputs={"extracted_text": text, "company_name": company, "scenario_id": "single_run"})

    OUTPUT.mkdir(exist_ok=True)
    for task in crew.tasks:
        answer = str(task.output.raw) if task.output else ""
        (OUTPUT / f"{task.name}.txt").write_text(answer, encoding="utf-8")
        print(f"\n{task.agent.role}\n{answer}")


if __name__ == "__main__":
    main()
