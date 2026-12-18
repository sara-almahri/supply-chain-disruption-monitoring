"""The extraction runs of Section 3.4: the framework prompt on GPT-4o through LangChain, ten runs on the 17 documents.

    python chapter3/run_extraction.py --runs 10 [--out chapter3/stored_runs]

Each document of chapter3/documents is sent once per run, in one request, with the prompt of
chapter3/prompts/extraction_prompt.txt (Appendix A.1); the document replaces {text}. The model is gpt-4o through the
LangChain ChatOpenAI interface, which sends its default temperature of 0.7. Each answer is saved unchanged as
<out>/run_<k>/<document>.txt; an answer already saved is not requested again. The key is read from the environment or
from .env (OPENAI_API_KEY).
"""
import argparse
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
DOCUMENTS = REPO / "chapter3" / "documents"
PROMPT = REPO / "chapter3" / "prompts" / "extraction_prompt.txt"
MODEL, TEMPERATURE = "gpt-4o", 0.7


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--out", type=Path, default=REPO / "chapter3" / "stored_runs")
    args = parser.parse_args()
    load_dotenv(REPO / ".env")
    from langchain_community.chat_models import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate

    chain = ChatPromptTemplate.from_template(PROMPT.read_text(encoding="utf-8")) | ChatOpenAI(model=MODEL,
                                                                                            temperature=TEMPERATURE)
    for run in range(1, args.runs + 1):
        folder = args.out / f"run_{run}"
        folder.mkdir(parents=True, exist_ok=True)
        for document in sorted(DOCUMENTS.glob("*.txt")):
            target = folder / document.name
            if target.exists():
                continue
            answer = chain.invoke({"text": document.read_text(encoding="utf-8")})
            target.write_text(answer.content.strip(), encoding="utf-8")
            print(f"run {run}: {document.stem}", flush=True)


if __name__ == "__main__":
    main()
