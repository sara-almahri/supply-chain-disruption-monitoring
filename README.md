# Supply chain disruption monitoring: framework, evaluation data, and results

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sara-almahri/supply-chain-disruption-monitoring/blob/main/notebooks/reproduce_results.ipynb)

This repository holds the code, the data and the stored results that accompany the PhD thesis *Large language models
and agentic AI for supply chain visibility and disruption response* (Sara AlMahri, University of Cambridge, December
2026). The scores reported in Chapters 3 to 5 can be recomputed from the stored model outputs, in the browser with the
[Colab notebook](notebooks/reproduce_results.ipynb) or on a computer, without an API key or a graph database.

## Contents

```text
chapter3/                    Extraction of entities and relations from text (Chapter 3)
    documents/               17 evaluation documents from English Wikipedia, with their sources
    ground_truth/            Entities and relations of each document
    prompts/                 Extraction prompt and its few-shot and reworded variants
    stored_runs/             Outputs of the ten GPT-4o runs
    disambiguation/          Entities of one extraction run, the reference grouping and the groupings of three methods
    comparison_runs/         Outputs of the prompt variants and of the other models, three runs each
    scores/                  Computed scores
agents/, tools/, config/     The multi-agent pipeline: agents, their tools and their prompts (Chapter 4)
crew.py, main.py             Assembly of the pipeline, and a single run on a news article
dataset/                     Supply network of Chapters 4 and 5, and its cleaning rules
offline/                     Path tracing, risk scoring and name resolution in Python, without a graph database
evaluation/                  Evaluation of the pipeline (Chapters 4 and 5)
    relevance_benchmark/     1,117 articles with their specifications, ground truth and scripts
    scenarios/               30 scenarios with their ground truth, paraphrases and noisy versions
    results/                 Stored runs and computed scores of the benchmark, the scenarios and the case study
scripts/                     Running and scoring the scenarios, the case study, and loading the network
analysis/                    Metric definitions (METRICS.md), metrics module and printed tables
figures/                     Scripts that draw the data figures
notebooks/                   Notebook that recomputes the results
ENVIRONMENT.md               Package versions, language models and run settings
```

## Tables and figures of the thesis

| Thesis | Data | Script |
|---|---|---|
| Tables 3.1 and 3.3 | `chapter3/stored_runs/`, `chapter3/ground_truth/` | `chapter3/score_extraction.py` |
| Table 3.2 | `chapter3/disambiguation/` | `chapter3/disambiguate.py`, `chapter3/score_disambiguation.py` |
| Table 3.4, and the second set of runs in Section 3.4.2 | `chapter3/comparison_runs/` | `chapter3/score_comparison.py` |
| Figures 3.7 and 3.8 | `chapter3/scores/extraction_scores.json` | `figures/figures_chapter3.py` |
| Table 4.4 and Figure 4.7 | `dataset/supply_network.csv` | `analysis/tables.py`, `figures/figures_network_snapshot.py` |
| Tables 4.5 to 4.7 | `evaluation/relevance_benchmark/`, `evaluation/results/relevance_benchmark/` | `evaluation/relevance_benchmark/score.py` |
| Table 4.8 and Figure 4.8 | `evaluation/results/case_study/` | `analysis/tables.py`, `figures/figures_case_study.py` |
| Tables 5.4 to 5.9 | `evaluation/scenarios/`, `evaluation/results/scenario_runs/` | `scripts/score_scenarios.py`, `scripts/analyse_scenarios.py` |
| Figures 5.2 and 5.3 | `evaluation/results/scenario_scores/scenario_analysis.json` | `figures/figures_chapter5.py` |
| Appendix B.1 (prompts) | `config/agents.yaml`, `config/tasks.yaml` | |

`python -m analysis.tables` prints these tables in the form of the thesis.

## Key results

| Chapter | Result |
|---|---|
| 3 | GPT-4o, zero-shot, on 17 documents: entity F1 0.536 and MCC 0.476; relation F1 0.337 and MCC 0.346 (means over ten runs) |
| 4 | Detection on 120 positive and 997 negative articles: precision 0.992, recall 1.000, MCC 0.995 (95% interval 0.986 to 1.000); MCC 0.439 with the timing and industry checks switched off |
| 5 | Decisions correct in 0.833 (GPT-4o), 0.847 (gpt-4.1) and 0.753 (gpt-5-mini) of 150 runs per model; correct and within budget in 0.640, 0.653 and 0.547 |

## Reproducing the results

No language model is called, and no API key or Neo4j instance is needed. The commands take about ten minutes.

```bash
git clone https://github.com/sara-almahri/supply-chain-disruption-monitoring.git
cd supply-chain-disruption-monitoring
pip install -r requirements.txt

python chapter3/score_extraction.py              # Tables 3.1 and 3.3
python chapter3/score_comparison.py              # Table 3.4
python chapter3/score_disambiguation.py          # Table 3.2
python -m evaluation.relevance_benchmark.score   # Tables 4.5 to 4.7
python scripts/score_scenarios.py                # Table 5.5
python scripts/analyse_scenarios.py              # Tables 5.4 and 5.6 to 5.8
python -m analysis.tables                        # prints the tables of Chapters 3 to 5

python -m offline.check_references               # recomputes the ground truth of Chapters 4 and 5
python -m unittest discover -s analysis/tests -t .
python -m unittest discover -s offline/tests -t .
```

Each scoring script writes its score file again. The notebook runs the same commands and compares the recomputed scores
with the stored ones.

## Running the pipeline

Running the agents needs Python 3.12, an OpenAI API key and a Neo4j instance (5.11 or later, with the APOC library).

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements_pipeline.txt
cp .env.example .env                             # Neo4j address and credentials, OpenAI API key

python scripts/load_network.py                   # load the supply network; replaces the content of the database
python scripts/generate_company_embeddings.py    # company embeddings for the Product Search Agent
python main.py --article article.txt --company "Mercedes-Benz Group AG"
```

The four evaluated agents run by default; `--all-agents` adds the Product Search and Alternative Sourcing Agents. The
runs of the thesis are made with `evaluation/relevance_benchmark/run_pipeline.py` (Chapter 4),
`scripts/run_case_study.py` (Section 4.5) and `scripts/run_scenarios.py` (Chapter 5);
`chapter3/run_extraction.py` and `chapter3/run_comparison.py` make the extraction runs of Chapter 3, and
`evaluation/relevance_benchmark/generate.py` writes and checks the benchmark articles.

## Data sources and licences

- The Chapter 3 documents are text from English Wikipedia, listed with their addresses in
  [chapter3/documents/SOURCES.md](chapter3/documents/SOURCES.md).
- The supply network was compiled from commercial and publicly available sources and gives partial coverage of electric
  vehicle manufacturing and its critical mineral suppliers ([dataset/README.md](dataset/README.md)).
- The articles of the benchmark and of the scenarios are synthesised. They describe invented events, including their
  datelines and the statements attributed to real people and organisations, and are not news reports.
- The input of the case study, the Encyclopaedia Britannica entry "Russia-Ukraine War", is under copyright and is not
  included; its address is in `evaluation/results/case_study/article_source.json`.

The code and data are licensed under [CC BY-NC 4.0](LICENSE), except the Wikipedia text in `chapter3/documents/` and the
files derived from it (`chapter3/ground_truth/`, `chapter3/stored_runs/`, `chapter3/comparison_runs/`,
`chapter3/disambiguation/` and the demonstrations in `chapter3/prompts/extraction_prompt_few_shot.txt`), which are licensed under
[CC BY-SA 4.0](LICENSE-CC-BY-SA-4.0.txt).

## Citation

```bibtex
@misc{almahri2026scdm,
  author       = {AlMahri, Sara},
  title        = {Supply chain disruption monitoring: Framework, evaluation data, and results},
  year         = {2026},
  month        = dec,
  note         = {Version 1.1},
  howpublished = {\url{https://github.com/sara-almahri/supply-chain-disruption-monitoring}}
}
```

Related publications:

- AlMahri, S., Xu, L. and Brintrup, A. (2026). Enhancing supply chain visibility with knowledge graphs and large
  language models. *International Journal of Production Research*, 64(6), 2178–2209.
  [doi:10.1080/00207543.2025.2575841](https://doi.org/10.1080/00207543.2025.2575841)
- AlMahri, S., Xu, L. and Brintrup, A. (2025). Automating supply chain disruption monitoring via an agentic AI
  approach. Available at SSRN 5317578.
