# Chapter 3: extraction of entities and relations

Evaluation of Section 3.4: how accurately and completely the framework extracts entities and relations from text.

The dataset was built from English Wikipedia pages on electric vehicle manufacturers and their supply chains. It holds
17 documents; each joins the opening text of up to three pages, at most 4,000 characters from each. The documents were
annotated manually against the ontology, with the definitions of the entity and relation types (Appendix A.1 of the
thesis) as the annotation rules. A second annotator then checked the annotated items against the text. The ground truth
holds 1,158 entities and 611 relations.

| Path | Contents |
|---|---|
| `documents/` | The 17 documents and the Wikipedia pages they come from (`SOURCES.md`) |
| `ground_truth/` | Entities and relations of each document, under the name of the document |
| `prompts/` | The extraction prompt, and its few-shot and reworded variants |
| `stored_runs/run_1` to `run_10` | Outputs of the ten GPT-4o runs (Tables 3.1 and 3.3) |
| `comparison_runs/<configuration>/run_1` to `run_3` | Outputs of each configuration of Table 3.4 |
| `disambiguation/` | Entity disambiguation (Table 3.2): the entities of one extraction run (`nodes.json`, from `extraction_run/`), the reference grouping and the groupings of the three methods (`groupings/`) |
| `scores/` | Scores written by `score_extraction.py` and `score_comparison.py`, by entity and relation type |

The ground truth and the outputs share one format: a line `Node ID: <name>, Type: <type>` for each entity, and a line
`Source: <name>, Source Type: <type>, Relationship: <type>, Target: <name>, Target Type: <type>` for each relation.

The reference grouping of the disambiguation was prepared with a language model other than the evaluated GPT-4o,
with a sample of the groups checked manually. The three methods are scored on the 629 entities that appear both in
the groups returned by GPT-4o and in the reference grouping.

`comparison_runs/framework_prompt` has the prompt and the model of the stored runs; on all 17 documents it is the second
set of runs of Section 3.4.2. The two documents used as demonstrations in the few-shot prompt
(`comparison_runs/demonstration_documents.json`) are excluded from the scores of Table 3.4.

```bash
python chapter3/score_extraction.py                 # scores/extraction_scores.json
python chapter3/score_comparison.py                 # scores/comparison_scores.json
python chapter3/score_disambiguation.py             # scores/disambiguation_scores.json
python chapter3/disambiguate.py tfidf               # recomputes a baseline grouping (also string-matching, llm)
python chapter3/run_extraction.py --runs 10         # the ten extraction runs (OpenAI API key)
python chapter3/run_comparison.py --max-usd 40      # the configurations of Table 3.4 (OpenAI API key)
```
