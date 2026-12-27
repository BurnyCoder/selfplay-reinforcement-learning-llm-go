"""Require exact teacher-forced decoder states, tokens and visible positions before acceleration."""
from types import SimpleNamespace

import pytest
import torch

from go_study.decode_check import WIDTHS, decide
from go_study.decode_replay import copy_recurrent, groups


def test_replay_never_accepts_a_changed_state_or_an_incomplete_benchmark():
    rows = [{"width":w,"tokens":48,"samples":2,"exact":True,
             "eager":[2.,2.,2.],"replay":[1.,1.,1.],"max_abs":0.} for w in WIDTHS]
    assert decide(rows)["enable"]
    assert decide(rows)["speedup"]==2
    for field,replacement in [("tokens",0),("samples",1),("exact",False),("max_abs",1.e-10),
                              ("replay",[2.,2.,2.]),("eager",[float("nan")]*3)]:
        previous = rows[0][field]
        rows[0][field] = replacement
        assert not decide(rows)["enable"]
        rows[0][field] = previous
    assert not decide(rows[:-1])["enable"]


def test_decoder_groups_follow_actual_attention_markers():
    stack = [SimpleNamespace(block_type=s) for s in ("linear_attention","linear_attention",
                                                    "full_attention","linear_attention","full_attention")]
    assert list(groups(stack))==[(stack[:2],stack[2]),(stack[3:4],stack[4])]
    with pytest.raises(ValueError):
        list(groups(stack[:-1]))
    with pytest.raises(ValueError):
        list(groups([SimpleNamespace(block_type="unknown")]))


def test_restore_recurrence_in_place_and_leave_attention_keys_alone():
    def cache(v):
        return SimpleNamespace(layers=[
            SimpleNamespace(conv_states={0:torch.tensor([v])},recurrent_states={0:torch.tensor([v+1])},
                            cumulative_length_linear=torch.tensor(v+2)),
            SimpleNamespace(keys=torch.tensor(v+3))])
    src,dest = cache(100),cache(10)
    conv = dest.layers[0].conv_states[0]
    copy_recurrent(dest,src)
    assert conv is dest.layers[0].conv_states[0] and conv.item()==100
    assert dest.layers[0].recurrent_states[0].item()==101
    assert dest.layers[0].cumulative_length_linear.item()==102
    assert dest.layers[1].keys.item()==13
