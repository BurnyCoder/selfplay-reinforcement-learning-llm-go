"""Merge active, left-padded dynamic Qwen caches during a single searched turn.

Follow the native layer types, buffer axes and counters in
https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/cache_utils.py#L104-L153
and https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/cache_utils.py#L1265-L1530
"""
import torch
from torch.nn.functional import pad


def pad_inputs(rows,blank,device):
    """Align the final input token and keep rotary positions local to each sequence."""
    width = max(map(len,rows))
    x = torch.tensor([[blank]*(width-len(row))+row for row in rows],device=device)
    mask = torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in rows],device=device)
    return x,mask,(mask.cumsum(-1)-1).clamp_min(0)


def combine(cache,mask,extra,additional):
    """Combine histories after removing only initial masked storage. Never discard a real token."""
    length = max(int(mask.sum(1).max()),int(additional.sum(1).max()))

    def align(x):
        # A negative left pad trims obsolete all-masked columns after a completed row departed.
        return pad(x,(length-x.shape[-1],0))

    def stack(a,b):
        # Dynamic keys and values store sequence at axis -2, ahead of the head dimension.
        both = torch.cat([pad(x,(0,0,length-x.shape[-2],0)) for x in (a,b)],0)
        # A prefill may leave nonzero projections at masked positions. The independent row
        # reconstruction starts with zero storage. Match it even on these unused elements.
        return both.masked_fill_(~expected[:,None,:,None],0)

    if not length:
        raise ValueError("An active sequence must have content")
    joined = torch.cat((align(mask),align(additional)),0)
    # The source inputs are left padded. Assert that there are no internal holes or lost tokens.
    counts = torch.cat((mask.sum(1),additional.sum(1)))
    expected = torch.arange(length,device=mask.device)[None,:]>=length-counts[:,None]
    if not torch.equal(joined.bool(),expected):
        raise ValueError("Expected strictly left-padded active sequences")
    for layer,new in zip(cache.layers,extra.layers,strict=True):
        if type(layer) is not type(new):
            raise ValueError("Incompatible cache layers")
        if hasattr(layer,"conv_states"):
            if layer.record_past or new.record_past:
                raise ValueError("Unexpected speculative decoding states")
            for key in ("conv_states","recurrent_states"):
                old,other = getattr(layer,key),getattr(new,key)
                setattr(layer,key,{i:torch.cat((buf,other[i]),0) for i,buf in old.items()})
            # The counter describes the physical time axis. Each prompt's logical time is mask.sum().
            layer.cumulative_length_linear.fill_(length)
        else:
            if layer.keys.shape[-2]!=mask.shape[1] or new.keys.shape[-2]!=additional.shape[1]:
                raise ValueError("Cache length and attention mask differ")
            layer.keys = stack(layer.keys,new.keys)
            layer.values = stack(layer.values,new.values)
    return cache,joined
