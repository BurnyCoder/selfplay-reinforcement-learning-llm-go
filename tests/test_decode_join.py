"""Admit new answers without changing a continuing row's history, draw stream or attention."""
from copy import deepcopy

import pytest
import torch

from go_study.az_sampling import Sampler
from go_study.decode_join import combine, pad_inputs


def test_draws_stay_with_their_prompts_through_deletion_and_admission():
    group = Sampler([[1],[4,2],[5]],125)
    one = Sampler([[4,2]],125)
    two = Sampler([[7]],125)
    for _ in range(13):
        draws = group.draw(torch.ones((3,45)))
        assert torch.equal(draws[[1]],one.draw(torch.ones((1,45))))
    group.select([1])
    other = Sampler([[7]],125)
    assert torch.equal(other.draw(torch.ones((1,45))),two.draw(torch.ones((1,45))))
    group.extend(other)
    for _ in range(28):
        x = group.draw(torch.ones((2,45)))
        assert x.tolist()==[s.draw(torch.ones((1,45))).item() for s in (one,two)]


def tiny():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    torch.manual_seed(5)
    cfg = Qwen3_5TextConfig(vocab_size=48,hidden_size=32,intermediate_size=48,head_dim=16,
                            num_attention_heads=2,num_key_value_heads=1,linear_key_head_dim=8,
                            linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=2,
                            num_hidden_layers=2,layer_types=["linear_attention","full_attention"],
                            rope_parameters={"rope_type":"default","rope_theta":10000.0,
                                             "mrope_section":[1,1,0],"partial_rotary_factor":0.25})
    cfg._attn_implementation = "sdpa"
    return Qwen3_5TextModel(cfg).eval()


@torch.inference_mode()
@pytest.mark.parametrize("admitted",[[7,11,1],[9,4,9,10,3,7,5,14,9,4,1,2]])
def test_real_hybrid_cache_with_shorter_and_longer_new_prompts(admitted):
    model = tiny()
    device = torch.device("cpu")

    def prefill(rows):
        x,m,p = pad_inputs(rows,0,device)
        out = model(input_ids=x,attention_mask=m,position_ids=p,use_cache=True)
        return out.cache,m

    # Drop a finished, longest row. Continuing rows are reversed and a new row joins.
    rows = [[1,2,3,4,5,6,7,8,9],[7,4,3,1],[2,4,5,5,4,3,2,1]]
    past,mask = prefill(rows)
    index = torch.tensor([2,1])
    past.reorder_cache(index)
    mask = mask.index_select(0,index)
    extra,new_mask = prefill([admitted])
    left,right = deepcopy(past),deepcopy(extra)
    a,b = mask.clone(),new_mask.clone()
    merged,m = combine(past,mask,extra,new_mask)
    assert m.sum(1).tolist()==[8,4,len(admitted)]
    assert m.shape[1]==max(8,len(admitted))
    for k in range(4):
        x = torch.tensor([[2+k],[3],[5]])
        def step(cache,mask,token):
            pos = mask.sum(1,keepdim=True)
            mask = torch.cat((mask,torch.ones_like(pos)),dim=1)
            y = model(input_ids=token,attention_mask=mask,position_ids=pos,cache=cache,use_cache=True)
            return y.last_hidden_state,mask
        h,m = step(merged,m,x)
        first,a = step(left,a,x[:2])
        last,b = step(right,b,x[2:])
        torch.testing.assert_close(h,torch.cat((first,last)),atol=2e-6,rtol=2e-5)
        assert merged.get_seq_length()==m.shape[1]
        assert merged.layers[1].get_seq_length()==m.shape[1]

def test_masked_kv_storage_is_zero_even_if_left_padding_generated_nonzero_values():
    """An ordinary activation at a padding position need not be zero after projections."""
    from types import SimpleNamespace

    from go_study.flow_check import reference_append

    def fake(rows):
        kv = torch.tensor(rows)[:,None,:,None]
        return SimpleNamespace(layers=[SimpleNamespace(keys=kv,values=kv+10)])

    x,y = fake([[61,62,1,2,3],[4,5,6,7,8]]),fake([[99,9]])
    a,b = torch.tensor([[0,0,1,1,1],[1,1,1,1,1]]),torch.tensor([[0,1]])
    ref,expected = reference_append(deepcopy(x),a,deepcopy(y),b)
    merged,mask = combine(x,a,y,b)
    assert torch.equal(mask,expected)
    for name in ("keys","values"):
        actual = getattr(merged.layers[0],name)
        wanted = getattr(ref.layers[0],name)
        assert torch.equal(actual[:,0,:,0][mask.bool()],wanted[:,0,:,0][mask.bool()])
        assert torch.equal(actual,wanted)
