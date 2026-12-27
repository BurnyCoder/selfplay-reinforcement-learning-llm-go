"""Reuse exact-shape CUDA captures serially, never mixing adapters or simultaneous searches.

See https://docs.pytorch.org/docs/2.16/notes/cuda.html#sharing-memory-across-captures
Only one batch is live at a time. A whole partition always replays in capture order,
returns a clone and leaves the attention cache outside the graph memory pool.
"""
from copy import copy

import torch

from .decode_partition import Partition, shared_cache


def view(storage,n):
    """Use one static backing allocation, slicing to n before capturing any arithmetic."""
    def rows(layer):
        if layer is None:
            return None
        live = copy(layer)
        for key in ("conv_states","recurrent_states"):
            if not all(0<n<=len(buf) for buf in getattr(layer,key).values()):
                raise ValueError("Invalid active width")
            setattr(live,key,{i:buf[:n] for i,buf in getattr(layer,key).items()})
        # A capture warmup must not advance the count in an outgoing, reordered cache.
        live.cumulative_length_linear = torch.zeros_like(layer.cumulative_length_linear)
        return live

    result = copy(storage)
    result.layers = [rows(layer) for layer in storage.layers]
    return result


class Bank:
    """A single actor's inference scratch space. Reset actual prompt states on every switch."""

    def __init__(self,model,cache,capacity):
        self.model = model
        self.capacity = capacity
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        self.storage = shared_cache(cache,capacity)
        self.items = {}

    def scratch(self,n):
        return view(self.storage,n)

    def __call__(self,model,cache,x):
        """New inputs are fresh prefills or independently compacted rows, never unreleased views."""
        n = len(x)
        if model is not self.model or not 1<=n<=self.capacity:
            raise ValueError("Cannot reuse a capture across actors or outside the measured widths")
        if n in self.items:
            self.items[n].reset(cache)
        else:
            for src,dst in zip(cache.layers,self.storage.layers,strict=True):
                if dst is None:
                    continue
                for field in ("conv_states","recurrent_states"):
                    for i,t in getattr(src,field).items():
                        if t.untyped_storage().data_ptr()==getattr(dst,field)[i].data_ptr():
                            raise ValueError("New capture would overwrite the active recurrent state")
            self.items[n] = Partition(model,cache,x,n,bank=self)
        return self.items[n]
