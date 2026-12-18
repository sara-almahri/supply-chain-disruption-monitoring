# Evaluation of the pipeline

All articles in this folder are synthesised. They describe invented events, including the statements attributed to real
people and organisations.

## Relevance benchmark (Chapter 4)

`relevance_benchmark/` holds the benchmark of Section 4.4.1 and Appendix C.6: 1,117 articles, each evaluated for one
monitored firm (BMW, Mercedes-Benz or Tesla).

| Type | Articles | What the article reports |
|---|---:|---|
| P | 120 | An ongoing disruption that reaches the firm's Tier-1 to Tier-4 suppliers |
| N1 | 300 | Business news with no disruption |
| N2 | 250 | An ongoing disruption in a country in none of the three networks |
| N3 | 150 | A disruption that is over or historical |
| N4 | 297 | An ongoing disruption confined to an industry from which the firm has no supplier in that country |

| Path | Contents |
|---|---|
| `specifications.json` | The facts from which each article was written, drawn at random with a fixed seed. Of the 1,120 items designed, three of type N4 (N4-029, N4-127, N4-186) were removed because their labels could not be confirmed |
| `test_set.json` | The identifiers of the 1,117 items |
| `articles/` | The articles. The status `accepted` means that the article passed the checks, `audited` that the audit of Appendix C.6 confirmed its label |
| `ground_truth/` | Label, disrupted paths, risk scores and actions computed from the specification |
| `repeat_sample.json` | The 112 items of the five further runs |
| `prompts/` | Prompts of the article generator and of the two article checks |

The scripts draw the specifications (`specify.py`), compute the ground truth (`ground_truth.py`), write and check the
articles (`generate.py`, into a separate folder `generated/`), run the pipeline and
the comparison system (`run_pipeline.py`, `run_comparison.py`) and score the runs (`score.py`).

## Scenarios (Chapter 5)

`scenarios/` holds the 30 scenarios of Section 5.5.1: ten articles, each evaluated for the three firms.

| Path | Contents |
|---|---|
| `scenarios.json` | Identifier, monitored company and article of each scenario |
| `scenario_specifications.json` | What each article reports, with the basis of each field |
| `ground_truth/` | The reference of each scenario: disruption analysis, disrupted paths, risk scores and actions |
| `paraphrases/`, `noisy_articles/` | Three paraphrases and three noise levels of each article |

## Results

| Path | Contents |
|---|---|
| `results/relevance_benchmark/` | `pipeline/run_1` on all items, `run_2` to `run_6` on the 112 repeated items, `comparison/`, and `scores.json` |
| `results/scenario_runs/` | Records of the 630 runs by condition and model, and the complete agent outputs in `agent_outputs/` |
| `results/scenario_scores/` | Scores per run (`scenario_runs.csv`), agent decisions (`scenario_scores.json`) and the measures of the protocol (`scenario_analysis.json`) |
| `results/case_study/` | Agent answers, disrupted paths, risk scores and run summary of Section 4.5 |
