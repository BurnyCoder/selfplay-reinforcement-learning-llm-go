"""A change in a single hidden value, cache, active width, or transfer invalidates the run."""
from copy import deepcopy

import pytest

from go_study.flow_check import WIDTHS, decide, describe


def evidence():
    return [{"width":w,"features":w*1024,"exact":True,"different_features":0,"max_abs":0.0,
             "unequal_cache_tensors":0,"prior":0.4,"bank":0.1,"incoming":i>=16}
            for offset in range(3) for i,w in enumerate(WIDTHS)]


def test_repeated_exact_results_are_required_before_timing_counts():
    checks = evidence()
    assert decide(checks)=={"enable":True,"ratio":4.0}
    assert decide([dict(t,bank=0.38) for t in checks])["enable"] is False
    changed = deepcopy(checks)
    changed[-1].update(unequal_cache_tensors=1,exact=False)
    assert not decide(changed)["enable"]
    for damaged in (checks[:-1],checks[::-1],[dict(x,features=12) for x in checks]):
        with pytest.raises(ValueError):
            decide(damaged)


def test_tampering_is_not_silently_reflected_in_the_website():
    from go_study.az_greedy import FILE
    from go_study.registry import digest

    checks = evidence()
    r = {"rows":checks,"decision":decide(checks),"input":digest(FILE),"resources":{},
         "completed":"now","revision":"main"}
    assert describe(r)["decision"]["enable"]
    r["decision"]["enable"] = False
    with pytest.raises(ValueError):
        describe(r)
