"""Publishing denominators, hashes and paired changes is part of the analysis."""
from copy import deepcopy

import pytest

from go_study.records import read_json
from go_study.registry import RESULTS
from go_study.search_report import check, note, report

TIMING = "dev-timing9-post-A-01"
D = read_json(RESULTS/"search"/f"{TIMING}.json")
R = read_json(RESULTS/"runs"/f"{TIMING}.json")


def test_frozen_search_record_is_bound_to_the_run():
    check(R,D)
    for field in ("run_id","trials","opening_plies"):
        broken = deepcopy(D)
        broken[field] = None
        with pytest.raises(ValueError):
            check(R,broken)
    for key in ("sha256","block"):
        broken = deepcopy(D)
        broken["blocks"][0][key] = ""
        with pytest.raises(ValueError):
            check(R,broken)


@pytest.mark.parametrize("target,field",[
    ("all","terminal"),("selected","roots"),("opening","choices"),("all","visited"),
    ("early","neutral"),("early","decisions"),("early","reverse"),("early","changed")])
def test_bad_denominators_or_paired_counts_must_stop_rendering(target,field):
    broken = deepcopy(D)
    row = broken["early"]["blocks"][-1] if target=="early" else broken["blocks"][-1][target]
    row[field] += 1
    with pytest.raises(ValueError):
        check(R,broken)


def test_opening_summary_reports_in_both_directions():
    early = D["early"]["blocks"][-1]
    n = early["decisions"]
    text = note(D)
    for key in ("repeat","neutral"):
        assert f"{early[key]:,}/{n:,}" in text
    assert "playing strength" in text
    assert "traversals" in report(D)
    # A PUCT control with just visitor fractions must not imply a paired replay.
    basic = {k:v for k,v in D.items() if k!="early"}
    assert "second traversal" not in report(basic)


def test_separate_candidate_from_confirmed_efficacy_and_preserve_counts():
    from go_study.reports import collect
    from go_study.search_report import chart

    data = collect([R])
    assert data["counts"]["evaluated"]==0 and data["counts"]["trained"]==0
    assert data["runs"][0]["search_diagnostics"]==D
    assert chart(D).size==(1440,720)
    assert note(D) in report(D)
