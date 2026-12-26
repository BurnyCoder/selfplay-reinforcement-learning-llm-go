"""Exact-shape CUDA graph replay for Qwen inference. Training always uses eager autograd.

PyTorch guidance on static addresses, side-stream warmup and independent shared pools
https://docs.pytorch.org/docs/2.16/notes/cuda.html#graph-memory-management
https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md#sharing-memory-across-captures
"""
import torch


def verify(reference,observed):
    """No numerical tolerance. A changed value could alter a later branch of a search."""
    if any(not torch.equal(a,b) for a,b in zip(reference,observed,strict=True)):
        raise ValueError("CUDA graph predictions differ from the ordinary forward pass")


class Graphs:
    """One sequential worker, shared temporary memory, distinct static inputs per shape."""

    def __init__(self,width,limit):
        self.width,self.limit = width,limit
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.cache = {}
        self.checked = set()

    def changed(self):
        """Training and checkpoint restoration update tensors in place. Check each reused shape."""
        self.checked.clear()

    def _capture(self,model,args,report):
        """Warm up three times. No host copying, logging or Python decisions inside capture."""
        static = tuple(x.clone() for x in args)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                report(model(*static),"graph_warmup")
        torch.cuda.current_stream().wait_stream(self.stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,pool=self.pool,stream=self.stream):
            output = model(*static)
        return graph,static,output

    def forward(self,model,args,report):
        """Use a graph only for its exact input shape, never pad, regroup or trim real examples."""
        if model.training or torch.is_grad_enabled():
            raise ValueError("Inference graphs are unavailable during training")
        batch,width = args[0].shape
        if width!=self.width or not 1<=batch<=self.limit:
            return model(*args)
        if batch not in self.cache:
            self.cache[batch] = self._capture(model,args,report)
        graph,static,output = self.cache[batch]
        if batch not in self.checked:
            reference = model(*args)
            report(reference,"graph_check")
        for a,b in zip(static,args,strict=True):
            a.copy_(b)
        graph.replay()
        if batch not in self.checked:
            verify(reference,output)
            self.checked.add(batch)
        # Another graph may share this pool. Clone before returning to the synchronous logger.
        return tuple(v.clone() for v in output)
