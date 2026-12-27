"""Check the Qwen attention split independently from timing or the training process."""
from types import SimpleNamespace

import pytest
import torch

from go_study.publication import allowed


def test_new_source_includes_the_redistributable_license():
    from go_study.registry import ROOT
    name = "src/go_study/qwen.LICENSE"
    assert allowed(name)
    assert "Apache License" in (ROOT/name).read_text(encoding="utf-8")


def test_active_views_drop_ended_rows_without_reassigning_the_graph_buffers():
    from go_study.decode_partition import recurrent_view, shared_cache

    def layer():
        return SimpleNamespace(conv_states={0:torch.arange(15.).reshape(5,3)},
                               recurrent_states={0:torch.arange(20.).reshape(5,2,2)},
                               cumulative_length_linear=torch.tensor(11),record_past=False)
    real = layer()
    template = shared_cache(SimpleNamespace(layers=[real,object()]),8)
    fixed,unused = template.layers
    assert unused is None
    original = fixed.conv_states[0]
    assert original.shape==(8,3) and original.data_ptr()!=real.conv_states[0].data_ptr()
    live = recurrent_view(fixed,real,5)
    assert live is not fixed and live.conv_states is not fixed.conv_states
    assert live.conv_states[0].data_ptr()==original.data_ptr()
    assert live.cumulative_length_linear.item()==11
    for key in ("conv_states","recurrent_states"):
        views = getattr(live,key)
        assert torch.equal(views[0],getattr(real,key)[0])
        views[0] = views[0].index_select(0,torch.tensor([3,1]))
    reduced = recurrent_view(fixed,live,2)
    assert fixed.conv_states[0] is original
    assert torch.equal(reduced.conv_states[0],real.conv_states[0][[3,1]])
    assert torch.equal(reduced.recurrent_states[0],real.recurrent_states[0][[3,1]])
    with pytest.raises(ValueError):
        recurrent_view(fixed,real,1)


@torch.inference_mode()
def test_attention_split_matches_a_real_transformers_layer_and_cached_history():
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextConfig

    from go_study.decode_partition import after, attention, before

    torch.manual_seed(48)
    cfg = Qwen3_5TextConfig(hidden_size=24,num_attention_heads=2,num_key_value_heads=1,
                            num_hidden_layers=1,layer_types=["full_attention"],head_dim=16,
                            intermediate_size=32,attn_implementation="sdpa")
    cfg._attn_implementation = "sdpa"
    layer = Qwen3_5DecoderLayer(cfg,0).eval()
    a,b = DynamicCache(config=cfg),DynamicCache(config=cfg)
    for count in (5,1,1):
        x = torch.randn(4,count,24)
        angle = torch.randn(4,count,4)
        rotary = (angle.cos(),angle.sin())
        last = layer(x,position_embeddings=rotary,cache=a,attention_mask=None,use_cache=True)
        q,k,v,g = before(layer,x,rotary)
        y = attention(layer,q,k,v,None,b)
        assert torch.equal(last,after(layer,x,g,y))
        assert torch.equal(a.layers[0].keys,b.layers[0].keys)
        assert torch.equal(a.layers[0].values,b.layers[0].values)
