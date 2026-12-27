"""Deploy only validated widths on the measured backend. No graph survives a weight change."""
from copy import deepcopy

import torch

from .decode_check import EXPANDED, FILE
from .decode_replay import Decoder
from .decode_report import checked
from .records import read_json


class Replay:
    """Bind at most one live batch to a frozen actor. Discard captured kernels before training."""

    def __init__(self,log,widths,factory=Decoder,mode="piecewise"):
        self.mode = mode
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
                from . import partition_report

                if widths and partition_report.FILE.is_file():
                    current = read_json(partition_report.FILE)
                    if record["gpu"]==current["gpu"] and record["torch"]==current["torch"]:
                        mode = partition_report.validated(current)
                        if mode=="exact":
                            from . import flow_check

                            if flow_check.FILE.is_file():
                                trial = read_json(flow_check.FILE)
                                if (trial["gpu"]==current["gpu"] and trial["torch"]==current["torch"]
                                        and flow_check.describe(trial)["decision"]["enable"]):
                                    return cls(log,widths,mode="bank")
                        if mode in ("shared","exact"):
                            from .decode_partition import Partition

                            def factory(model,cache,x):
                                # Exact uses the active batch dimension in every operation.
                                return Partition(model,cache,x,capacity=max(widths) if mode=="shared" else len(x))

                            return cls(log,widths,factory,mode)
        return cls(log,widths)

    def clear(self):
        self.decoder = None
        self.bank = None
        self.checked = set()

    def compact(self):
        """A removal detaches the live history. The bank retains only the checked exact-width captures."""
        if self.mode=="bank":
            self.decoder = None
        elif self.mode!="shared":
            self.clear()

    def step(self,model,x,mask,positions,cache,*,first):
        """Test the first replay of a new graph set against the same prefilled prefix."""
        if x.ndim!=2 or x.shape[1]!=1:
            raise ValueError("Only a single decoded token may use the replay path")
        width = len(x)
        changing = self.decoder is not None and self.decoder.width!=width
        if changing:
            self.compact()
        if width not in self.enabled:
            out = model(input_ids=x,attention_mask=mask,position_ids=positions,cache=cache,use_cache=True)
            return out.last_hidden_state,out.cache
        if width not in self.checked:
            # Retain an independent correct cache for fallback, even after a reorder.
            ref = model(input_ids=x,attention_mask=mask,position_ids=positions,cache=deepcopy(cache),use_cache=True)
        if self.mode=="bank" and self.bank is None:
            from .decode_bank import Bank

            self.bank = Bank(model,cache,max(self.enabled))
        if self.decoder is None:
            self.decoder = (self.bank or self.factory)(model,cache,x)
        elif first or changing:
            self.decoder.reset(cache)
        observed = self.decoder.step(x,mask,positions,cache)
        if width not in self.checked:
            same = torch.equal(ref.last_hidden_state,observed)
            self.log.emit("replay_check",width=width,matched=same,mode=self.mode)
            if not same:
                self.clear()
                if self.mode in ("shared","bank"):
                    self.enabled.clear()
                else:
                    self.enabled.remove(width)
                return ref.last_hidden_state,ref.cache
            self.checked.add(width)
        return observed,cache
