"""The 1,117 items of the relevance benchmark (test_set.json)."""
import json

from evaluation.relevance_benchmark.specify import FOLDER


def test_items():
    """Identifiers of the benchmark items, sorted."""
    return json.loads((FOLDER / "test_set.json").read_text())["items"]
