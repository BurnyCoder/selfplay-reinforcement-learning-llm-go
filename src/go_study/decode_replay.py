"""Piecewise replay for Qwen3.5. The prompt, unbounded attention and scoring remain eager.

Method and implementation references in reports/reviews/35-decode-acceleration.md.
Only fixed-size linear-attention blocks run inside a CUDA graph. A new full-attention
step still calls the pinned model implementation on the original dynamic cache.
"""
from copy import copy, deepcopy

import torch


def groups(stack):
    """Split at every ordinary attention layer. Refuse an unsupported topology."""
    run = []
    for layer in stack:
        if layer.block_type=="linear_attention":
            run.append(layer)
        elif layer.block_type=="full_attention" and run:
            yield run,layer
            run = []
        else:
            raise ValueError("Unknown decoder layout")
    if run:
        raise ValueError("Expected a final full-attention layer")


def state_tensors(cache):
    """Enumerate exactly the state advanced by LinearAttentionLayer during one-token decode."""
    for layer in cache.layers:
        if hasattr(layer,"conv_states"):
            yield layer.cumulative_length_linear
            yield from layer.conv_states.values()
            yield from layer.recurrent_states.values()


def copy_recurrent(dst,src):
    """Preserve the device addresses captured earlier. Every new prompt replaces all states."""
    for target,x in zip(state_tensors(dst),state_tensors(src),strict=True):
        if target.shape!=x.shape or target.dtype!=x.dtype:
            raise ValueError("Recurrent cache shape or dtype changed")
        target.copy_(x)


def linear_step(stack,h,cache):
    """Use the original layer calls. Linear attention consumes neither rotary input nor a decode mask."""
    for layer in stack:
        h = layer(h,position_embeddings=None,attention_mask=None,cache=cache,use_cache=True)
    return h


class Piece:
    """One graph for a contiguous run of linear attention, using one static input buffer."""

    def __init__(self,layers,h,cache,stream):
        self.input = h.clone()
        self.graph = torch.cuda.CUDAGraph()
        # Warmup mutates a scratch copy. The true prefill cache is always restored after capture.
        active = torch.cuda.current_stream()
        stream.wait_stream(active)
        with torch.cuda.stream(stream):
            for _ in range(3):
                linear_step(layers,self.input,cache)
        active.wait_stream(stream)
        # Separate graph pools prevent the next piece overwriting outputs of the previous piece.
        with torch.cuda.graph(self.graph,stream=stream):
            self.output = linear_step(layers,self.input,cache)

    def __call__(self,h):
        self.input.copy_(h)
        self.graph.replay()
        return self.output


class Decoder:
    """One exact batch size and immutable player. Rebind the prompt before every sequence."""

    def __init__(self,model,cache,first_token):
        if model.training or torch.is_grad_enabled() or model.config._attn_implementation!="sdpa":
            raise ValueError("Expected the frozen Qwen SDPA actor under inference_mode")
        self.model = model
        self.width = len(first_token)
        self.stream = torch.cuda.Stream()
        self.scratch = copy(cache)
        # Do not keep growing KV tensors in a graph. The real attention cache is supplied each step.
        self.scratch.layers = [deepcopy(l) if hasattr(l,"conv_states") else None for l in cache.layers]
        h = model.embed_tokens(first_token)
        self.parts = [(Piece(block,h,self.scratch,self.stream),attention)
                      for block,attention in groups(model.layers)]
        self.reset(cache)

    def reset(self,cache):
        """Restore the history for this board. Never copy a different board's dynamic KV."""
        copy_recurrent(self.scratch,cache)
        # Cache.get_seq_length() may consult the first recurrent layer when building attention masks.
        # Make that the very same object the graphs advance. Each call owns its cache exclusively.
        cache.layers = [old if fixed is None else fixed
                        for old,fixed in zip(cache.layers,self.scratch.layers,strict=True)]

    def step(self,x,mask,positions,cache):
        """Mirror Qwen3_5TextModel.forward for a single cached token, returning final hidden states."""
        from transformers.masking_utils import create_causal_mask

        if x.shape!=(self.width,1) or torch.is_grad_enabled() or self.model.training:
            raise ValueError("Only one-token inference can replay")
        h = self.model.embed_tokens(x)
        # https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1320-L1367
        causal = create_causal_mask(config=self.model.config,inputs_embeds=h,attention_mask=mask,
                                    cache=cache,position_ids=positions)
        rotation = self.model.rotary_emb(h,positions[None].expand(3,-1,-1))
        for piece,layer in self.parts:
            h = piece(h)
            h = layer(h,position_embeddings=rotation,attention_mask=causal,position_ids=positions,
                      cache=cache,use_cache=True)
        return self.model.norm(h)
