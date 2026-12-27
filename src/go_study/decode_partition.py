"""Replay fixed projections while unpadded dynamic attention sees every real token.

before, attention and after adapt Qwen3_5Attention and Qwen3_5DecoderLayer in
https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L847-L992
Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
Licensed under Apache-2.0, see qwen.LICENSE. Modified for inference-only partitioning.
"""
from copy import copy

import torch

from .decode_replay import groups, linear_step


def before(layer,x,rotation):
    """Stop immediately before the cache append. The projections include the actual LoRA."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    a = layer.self_attn
    h = layer.input_layernorm(x)
    shape = (*x.shape[:-1],-1,a.head_dim)
    q,gate = a.q_proj(h).view(*x.shape[:-1],-1,2*a.head_dim).chunk(2,dim=-1)
    gate = gate.reshape(*x.shape[:-1],-1)
    q = a.q_norm(q.view(shape)).transpose(1,2)
    k = a.k_norm(a.k_proj(h).view(shape)).transpose(1,2)
    v = a.v_proj(h).view(shape).transpose(1,2)
    q,k = apply_rotary_pos_emb(q,k,*rotation)
    return q,k,v,gate


def attention(layer,q,k,v,mask,cache):
    """The pinned dispatch uses SDPA. Reuse its GQA, shape and mask handling unchanged."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    a = layer.self_attn
    k,v = cache.update(k,v,a.layer_idx)
    y,_ = sdpa_attention_forward(a,q,k,v,mask,dropout=0.0,scaling=a.scaling)
    return y.reshape(q.shape[0],q.shape[2],-1).contiguous()


def after(layer,x,gate,y):
    """Finish the untouched attention gate, output projection, residuals and MLP."""
    h = x+layer.self_attn.o_proj(y*torch.sigmoid(gate))
    return h+layer.mlp(layer.post_attention_layernorm(h))


def shared_cache(cache,capacity):
    """Allocate fixed addresses for recurrent state only. The true growing KV stays outside."""
    def fixed(layer):
        if not hasattr(layer,"conv_states"):
            return None
        if layer.record_past:
            raise ValueError("Expected standard Qwen recurrent cache")
        out = copy(layer)
        for key in ("conv_states","recurrent_states"):
            buffers = {i:x.new_zeros((capacity,*x.shape[1:])) for i,x in getattr(layer,key).items()}
            setattr(out,key,buffers)
        out.cumulative_length_linear = torch.zeros_like(layer.cumulative_length_linear)
        return out

    scratch = copy(cache)
    scratch.layers = [fixed(layer) for layer in cache.layers]
    return scratch


def recurrent_view(fixed,actual,n):
    """Bind the active prefix. Reordering this view cannot replace a captured tensor."""
    view = copy(fixed)
    for name in ("conv_states","recurrent_states"):
        rows = {}
        for i,buf in getattr(fixed,name).items():
            src = getattr(actual,name)[i]
            dest = buf[:n]
            if n>len(buf) or src.shape!=dest.shape or src.dtype!=dest.dtype:
                raise ValueError("Cache width or tensor metadata mismatch")
            dest.copy_(src)
            buf[n:].zero_()
            rows[i] = dest
        setattr(view,name,rows)
    fixed.cumulative_length_linear.copy_(actual.cumulative_length_linear)
    return view


def capture(fn,stream,pool=None):
    """Capture a fixed interval. The next interval reads its saved outputs at stable addresses."""
    active = torch.cuda.current_stream()
    stream.wait_stream(active)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    active.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream,pool=pool):
        outputs = fn()
    graph.replay()
    return graph,outputs


class Partition:
    """One graph for each gap between attention calls and one final output graph.

    A row beyond the live batch participates only in positionwise arithmetic or an
    independent recurrent state. It cannot append to the actual history or emit a token.
    """

    def __init__(self,model,cache,first_token,capacity=16,*,bank=None):
        if model.training or torch.is_grad_enabled() or model.config._attn_implementation!="sdpa":
            raise ValueError("Expected a frozen Qwen SDPA model")
        self.model = model
        self.capacity = capacity
        self.stream = bank.stream if bank else torch.cuda.Stream()
        pool = bank.pool if bank else None
        self.scratch = bank.scratch(capacity) if bank else shared_cache(cache,capacity)
        # Input rows and rotary angles are replaced with real activations at each step.
        self.input = model.embed_tokens(first_token.new_zeros((capacity,1)))
        self.rotation = model.rotary_emb(self.input,first_token.new_zeros((3,capacity,1)))
        self.parts = []
        self.saved = []
        previous = None
        for layers,layer in groups(model.layers):
            def interval(previous=previous,layers=layers,layer=layer):
                h = after(*previous) if previous else self.input
                h = linear_step(layers,h,self.scratch)
                return h,before(layer,h,self.rotation)

            graph,(h,(q,k,v,gate)) = capture(interval,self.stream,pool)
            y = torch.zeros_like(gate)
            self.parts.append((graph,layer,q,k,v,y))
            previous = (layer,h,gate,y)
            self.saved.append(previous)
        self.tail,self.output = capture(lambda:model.norm(after(*previous)),self.stream,pool)
        # Warmup and the initial replay touched scratch state. Install the exact real prefix now.
        self.reset(cache)

    def reset(self,cache):
        """Use a new prefill, or continue after the model ended some of the rows."""
        n = next(len(layer.keys) for layer in cache.layers if hasattr(layer,"keys"))
        if not 0<n<=self.capacity:
            raise ValueError("Batch exceeds graph width")
        cache.layers = [old if fixed is None else recurrent_view(fixed,old,n)
                        for old,fixed in zip(cache.layers,self.scratch.layers,strict=True)]
        self.width = n

    def step(self,x,mask,positions,cache):
        """Advance the full causal cache without imposing a maximum generation length."""
        from transformers.masking_utils import create_causal_mask

        n = self.width
        if x.shape!=(n,1) or torch.is_grad_enabled() or self.model.training:
            raise ValueError("Incorrect token shape or model state")
        h = self.model.embed_tokens(x)
        causal = create_causal_mask(config=self.model.config,inputs_embeds=h,attention_mask=mask,
                                    cache=cache,position_ids=positions)
        rotation = self.model.rotary_emb(h,positions[None].expand(3,-1,-1))
        self.input[:n].copy_(h)
        for dst,src in zip(self.rotation,rotation,strict=True):
            dst[:n].copy_(src)
        for graph,layer,q,k,v,y in self.parts:
            graph.replay()
            y[:n].copy_(attention(layer,q[:n],k[:n],v[:n],causal,cache))
        self.tail.replay()
        # The next replay overwrites output. Preserve this step for timing comparisons and callers.
        return self.output[:n].clone()
