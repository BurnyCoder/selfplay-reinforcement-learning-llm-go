"""Replay the numerical player, including the supervised forward and comparison outputs."""
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from go_study import az_report, az_run
from go_study.az_model import codec_for, specification
from go_study.az_numbers import digit_summary, ratings
from go_study.public_player import compare_probe, repository
from go_study.verbal import DIGIT_RUN, NAME, NUMBERS


def test_numeric_release_identity_and_cli(monkeypatch):
    cfg = specification(DIGIT_RUN)
    job = asdict(cfg.job)
    assert repository(job)==NUMBERS["model"]!=repository(asdict(specification().job))
    with pytest.raises(ValueError):
        repository({**job,"run_id":NAME})
    assert az_report.result_path(DIGIT_RUN)!=az_report.RESULT
    with pytest.raises(ValueError):
        az_report.result_path("bad-run")
    monkeypatch.setattr(az_run,"train",lambda spec,resume:(spec,resume))
    assert az_run.dispatch("resume",digits=True)==(cfg,True)
    assert az_run.dispatch("train")==(specification(),False)


def test_diagnostics_use_legal_actions_and_include_pass():
    codec = codec_for(DIGIT_RUN)
    row = codec.emit(np.zeros((83,9)).tolist())
    # Illegal score 8 must not change the tie, count or distance.
    more = np.zeros((83,9))
    more[0,8],more[1,3],more[-2,3],more[-1,8] = 4,4,4,4
    pair = codec.emit(more.tolist())
    d = {"legal":[1,2,81],"visits":[0,8,0]+[0]*78+[8]}
    a = ratings({**d,"text":row})
    b = ratings({**d,"text":pair})
    from collections import Counter

    out = digit_summary(Counter(a)+Counter(b),2)
    assert out["distinct"]==1.5 and out["rating_ties"]==out["visit_ties"]==1.
    assert out["constant"]==.5 and out["values"]==[1,0,0,0,0,0,0,0,1]
    assert [a["action_distance"],a["value_distance"]]==pytest.approx([4.,4.],abs=1e-14)
    assert b["action_distance"]==pytest.approx((4+2*9/(np.exp(4)+8))/3)
    assert b["value_distance"]==pytest.approx(36/(np.exp(4)+8))


def test_digits_checked_in_reload_and_swaps():
    c = codec_for(DIGIT_RUN)
    batch = [c.emit(np.roll(np.eye(9)[[0]*83],k,axis=1).tolist()) for k in (3,5)]
    r = dict(prompts=["a","b"],search_moves=[1,2],visits=[[1],[2]],logits=[[3]*82,[5]*82],
             tokens=[[17],[20]],reasons=["c","d"],values=[-.25,.25],
             **{k:[b[k] for b in batch] for k in ("digits","digit_tokens","digit_logits")})
    az_run.check_readout(c,r)
    compare_probe(r,deepcopy(r))
    for k in ("digits","digit_tokens","values","logits","wdl"):
        bad = deepcopy(r)
        if k=="wdl":
            bad[k] = [.5,.25,.25]
        elif k in ("digit_tokens","logits"):
            bad[k][0][0] += 1
        elif k=="digits":
            bad[k][0] = "6"*83
        else:
            bad[k][1] = -.25
        with pytest.raises(ValueError):
            compare_probe(r,bad)
        with pytest.raises(ValueError):
            az_run.check_readout(c,bad)


def test_start_bytes_are_matched_before_selfplay(tmp_path,monkeypatch):
    from go_study.records import write_json

    monkeypatch.setattr(az_report,"RESULT",tmp_path/"primary.json")
    with pytest.raises(ValueError):
        az_report.match_start("1")
    write_json(az_report.RESULT,{"reload":{"exports":{"start":"1"}},"evaluation":{"complete":True}})
    az_report.match_start("1")
    with pytest.raises(ValueError):
        az_report.match_start("2")
