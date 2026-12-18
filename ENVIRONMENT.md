# Software environment and language models

## Python packages

| File | Purpose |
|---|---|
| `requirements.txt` | Recomputing the reported results from the stored outputs: no API key, no Neo4j |
| `requirements_pipeline.txt` | Running the pipeline: the package versions with which the stored pipeline runs were made (Python 3.12.2) |

The main packages of the pipeline are crewai 1.9.3, openai 1.83.0 and neo4j 6.1.0.

Recomputed values can differ from the stored files in the last floating-point digit when another Python or NumPy
version sums in a different order. No reported value is affected.

## Language models

The record of each pipeline run lists every call to the language model, with the requested model, the snapshot that
served it and the tokens. The pipeline runners stop if a served snapshot differs from this table (`SNAPSHOTS` in
`scripts/pipeline_runner.py`).

| Use | Model snapshot | Temperature |
|---|---|---|
| Chapter 3: the ten stored extraction runs | GPT-4o through LangChain | 0.7 (LangChain default) |
| Chapter 3: entity disambiguation (Table 3.2) | `gpt-4o` | not sent (API default) |
| Chapter 3: prompt variants and second set of runs | `gpt-4o-2024-08-06` | 0.7 |
| Chapter 3: other models (Table 3.4) | `gpt-4-0613` | 0.7 |
| | `o3-mini-2025-01-31`, `gpt-5.5-2026-04-23` | model default |
| Chapter 4: benchmark articles | `gpt-4.1-2025-04-14` | 0.7 |
| Chapter 4: checks of the articles | `gpt-5-mini-2025-08-07` | model default |
| Chapters 4 and 5: the pipeline | `gpt-4o-2024-08-06` | not sent (API default) |
| Chapter 5: model substitution | `gpt-4.1-2025-04-14`, `gpt-5-mini-2025-08-07` | not sent (API default) |
| Chapter 5: paraphrases and noisy versions of the articles | gpt-4.1-mini | 0.9 |
| Case study: company look-up of the Product Search Agent | `text-embedding-3-small` | |

CrewAI takes the model of the agents from the environment variable `OPENAI_MODEL_NAME`, which the runners set.

## Runs

Every pipeline run builds a new crew. A run that stops with a system error is scored as wrong on every metric. A run
interrupted by the API or the graph database before the system answered has produced no system output and is run again.
