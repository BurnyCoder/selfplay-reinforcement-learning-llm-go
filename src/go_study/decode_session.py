"""Deploy only validated widths on the measured backend. No graph survives a weight change."""
from copy import deepcopy

import torch

from .decode_check import EXPANDED, FILE
from .decode_replay import Decoder
from .decode_report import checked
from .records import read_json


class Replay:
    """Hold only one graph set on the GPU. Fall back to the untouched reference after a mismatch."""

    def __init__(self,log,widths,factory=Decoder):
        self.enabled = set(widths)
        self.factory = factory
        self.log = log
        self.clear()

    @classmethod
    def measured(cls,log,device):
        """A missing record, different torch build or other device keeps the ordinary implementation."""
        widths = ()
        source = EXPANDED if EXPANDED.is_file() else FILE
        if source.is_file() and device.type=="cuda":
            record = read_json(source)
            if (record["torch"]==str(torch.__version__) and record["gpu"]==torch.cuda.get_device_name(device)):
                widths = checked(record)
        return cls(log,widths)

    def clear(self):
        self.decoder = None

    def step(self,model,x,mask,positions,cache,*,first):
        """Test the first replay of a new graph set against the same prefilled prefix."""
        if x.ndim!=2 or x.shape[1]!=1:
            raise ValueError("Only a single decoded token may use the replay path")
        width = len(x)
        if self.decoder is not None and self.decoder.width!=width:
            self.clear()
        if width not in self.enabled:
            out = model(input_ids=x,attention_mask=mask,position_ids=positions,cache=cache,use_cache=True)
            return out.last_hidden_state,out.cache
        if self.decoder is None:
            # The reference cache stays intact even if the replay check fails.
            original = deepcopy(cache)
            ref = model(input_ids=x,attention_mask=mask,position_ids=positions,cache=original,use_cache=True)
            self.decoder = self.factory(model,cache,x)
            observed = self.decoder.step(x,mask,positions,cache)
            same = torch.equal(ref.last_hidden_state,observed)
            self.log.emit("replay_check",width=width,matched=same)
            if not same:
                self.clear()
                self.enabled.remove(width)
                return ref.last_hidden_state,ref.cache
            return observed,cache
        if first:
            self.decoder.reset(cache)
        return self.decoder.step(x,mask,positions,cache),cache
