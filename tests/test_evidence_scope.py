"""Guard the boundary between recomputed results and archived predictions."""
from copy import deepcopy

import pymupdf
import pytest

from go_study.az_first import summary, validate
from go_study.publication import dataset_card
from go_study.records import read_json
from go_study.registry import RESULTS, ROOT
from go_study.verbal import NAME


def test_response_count_requires_one_length_per_distinct_input():
    """The search may reuse a response. The count excludes cache hits and stop tokens."""
    first = read_json(RESULTS / "checks" / f"{NAME}-first.json")
    validate(first)
    tree = first["tree_replay"]["1"]
    assert f"{tree['length_sum']:,} tokens" in summary(first)
    assert "counted once" in summary(first)
    for field, value in (("inputs", tree["queries"] + 1), ("length_sum", tree["maximum_length"] - 1),
                         ("median_length", tree["maximum_length"] + 1)):
        bad = deepcopy(first)
        bad["tree_replay"]["1"][field] = value
        with pytest.raises(ValueError):
            validate(bad)


def test_publications_distinguish_archived_predictions_from_recomputed_scores():
    """Readers of the article and the Hub should see the limits without following a link."""
    data = read_json(RESULTS / "study.json")
    card = dataset_card(data, "example").decode()
    assert "evidence-audit.md" in card and "Unverified" in card
    with pymupdf.open(ROOT / "reports/paper.pdf") as pdf:
        page, = [p for p in pdf if "WDL TV" in p.get_text()]
        assert "Unverified" in page.get_text()
        assert any("archived-matches.md" in a.get("uri", "") for p in pdf for a in p.get_links())
    assert (ROOT / "docs/data/study.json").read_bytes() == (RESULTS / "study.json").read_bytes()
