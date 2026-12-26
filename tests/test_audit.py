"""Adversarial fixtures for the public evidence behind the reinforcement learning claim."""
from math import log, sqrt

import pytest

from go_study.audit import compare, delta, trace, verify_updates
from go_study.go import State
from go_study.records import write_json, write_lines
from go_study.registry import digest


def test_recompute_search_loss_and_signed_outcome_against_trace():
    # The illegal coordinate has the largest logit. Two root edges have unequal visits.
    rows = [{"id":"g/0","prompt":"black","legal":[True,False,True],"target":[.75,0,.25],"outcome":1},
            {"id":"g/1","prompt":"white","legal":[True,False,True],"target":[.5,0,.5],"outcome":-1}]
    seq = {"examples":["g/0","g/1"],"prompts":["black","white"],
           "logits":[[log(3),100,0],[0,30,0]],"values":[.8,-.4]}
    ce = (-.75*log(.75)-.25*log(.25)+log(2))/2
    reference = {"policy":ce,"value_mse":.2,"loss":ce+.2}
    assert max(compare(seq,rows,reference).values())<1e-10
    for bad in [{"values":[.8,.4]},{"prompts":["white","black"]},{"examples":["g/1","g/0"]},
                {"logits":[[0,100,log(3)],[0,30,0]]},{"values":[float("nan"),-.4]}]:
        with pytest.raises(ValueError):
            compare({**seq,**bad},rows,reference)


def test_trace_keeps_committed_updates_across_recovery_and_segments(tmp_path):
    base = {"event":"train_batch","prompts":["test"],"logits":[[0]],"values":[0],"examples":["g/0"]}
    write_lines(tmp_path/"01.jsonl.zst",[{"event":"starting"},base,{"event":"update","step":1},
                                         base,{"event":"update","step":2},base])
    write_lines(tmp_path/"02.jsonl.zst",[{"event":"starting"},{"event":"resumed","updates":1},
                                         {**base,"values":[1]}])
    write_lines(tmp_path/"03.jsonl.zst",[{"event":"update","step":2},{"event":"complete"}])
    rows = list(trace(tmp_path,2))
    assert [r["step"] for r in rows]==[1,2]
    assert [r["values"] for r in rows]==[[0],[1]]
    assert "event" not in rows[0]
    with pytest.raises(ValueError):
        list(trace(tmp_path,3))


def test_two_pass_outcomes_use_both_signs_and_public_trace(tmp_path):
    """One effective batch with known White wins. No learner or CUDA needed."""
    start = State(9)
    pass_id = 81
    second = start.play(pass_id)
    assert second.play(pass_id).winner==-1
    d = {"source":"pure","visits":[0]*81+[16],"target":[0]*81+[1]}
    game = {"size":9,"winner":-1,"search":"puct","moves":[pass_id]*2,"decisions":[d,d]}
    games,order = tmp_path/"blocks/01.jsonl.zst",tmp_path/"blocks/01.selection.json"
    write_lines(games,({**game,"id":str(i)} for i in range(32)))
    ids = [f"{i}/{ply}" for i in range(32) for ply in (0,1)]
    write_json(order,ids)
    record = {"step":1,"examples":ids,"prompts":[start.prompt,second.prompt]*32,
              "logits":[[0]*82]*64,"values":[-.5,.5]*32}
    write_lines(tmp_path/"updates.jsonl.zst",[record])
    info = {"step":1,"examples":64,"block":1,"policy":log(82),"value_mse":.25,"loss":log(82)+.25}
    summary = {"updates":1,"examples":64,"metrics":[info],"blocks":[
        {"examples":64,"raw_sha256":digest(games),"selection_sha256":digest(order)}]}
    assert verify_updates(tmp_path,summary)["examples"]==64
    write_lines(tmp_path/"updates.jsonl.zst",[{**record,"values":[-.5]*64}])
    with pytest.raises(ValueError):
        verify_updates(tmp_path,summary)


def test_measure_actual_adapter_and_head_differences(tmp_path):
    import torch
    from safetensors.torch import save_file

    a,b = "text.q.lora_A.default.weight","text.q.lora_B.default.weight"
    start = {a:torch.tensor([[2.,0.]]),b:torch.zeros(2,1),"policy.weight":torch.ones(2,1),
             "value.bias":torch.tensor([0.]),"text.frozen":torch.tensor([3.])}
    end = {**start,b:torch.tensor([[3.],[4.]]),"value.bias":torch.tensor([.1])}
    save_file(start,tmp_path/"start.safetensors")
    save_file(end,tmp_path/"final.safetensors")
    wanted = {name:p.numel() for name,p in start.items() if name!="text.frozen"}
    result = delta(tmp_path/"start.safetensors",tmp_path/"final.safetensors",wanted,scale=2)
    assert result["text"]["changed"]==2
    assert result["policy"]["changed"]==0 and result["value"]["changed"]==1
    assert result["text"]["l2"]==sqrt(25)
    assert result["adapters"]=={"modules":1,"changed":1,"l2":20}
    save_file({**end,"text.frozen":torch.tensor([9.])},tmp_path/"bad.safetensors")
    with pytest.raises(ValueError):
        delta(tmp_path/"start.safetensors",tmp_path/"bad.safetensors",wanted,scale=2)
