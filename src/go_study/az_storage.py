"""Use a single copy of frozen Qwen parameters for two independent evaluation players.

Punica §3 https://arxiv.org/pdf/2310.18547#page=3 shares frozen weights across adapters.
Here the two players always run separately. No adapter selection or mixed-adapter kernel.
"""
import torch


def share_frozen(start,final):
    """Check all tensor bytes before rebinding. Run once before any CUDA graph capture."""
    # A CUDA graph holds fixed addresses for its entire life. Never change those after capture.
    # https://docs.pytorch.org/docs/2.16/notes/cuda.html#graph-memory-management
    actors = start,final
    if (start.replay is final.replay or start.memo is final.memo or
            any(a.training or a.replay.bank is not None or a.replay.decoder is not None or a.memo
                for a in actors)):
        raise ValueError("Require two fresh evaluation actors before any inference or capture")
    # Keep duplicate names visible. A new tied alias must also pass the adapter separation check.
    # https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html#torch.nn.Module.named_parameters
    first,other = (dict(a.named_parameters(remove_duplicate=False)) for a in actors)
    if first.keys()!=other.keys():
        raise ValueError("Different actor parameter sets")
    bases = []
    adapters = 0
    changed = False
    for name,p in first.items():
        q = other[name]
        if (p.requires_grad or q.requires_grad or p.dtype!=q.dtype or p.device!=q.device
                or p.shape!=q.shape or p.stride()!=q.stride() or not p.is_contiguous()):
            raise ValueError(f"Different or mutable parameter {name}")
        # A byte comparison distinguishes negative zero and prevents implicit type promotion.
        equal = torch.equal(p.flatten().view(torch.uint8),q.flatten().view(torch.uint8))
        if ".lora_" in name:
            adapters += 1
            changed |= not equal
        elif equal and name.startswith("text."):
            bases.append(name)
        else:
            raise ValueError(f"Unequal or unexpected frozen parameter {name}")
    # Storage pointers detect distinct tensors that refer to the same underlying bytes.
    if (not changed or not bases or
            {p.untyped_storage().data_ptr() for p in first.values()} &
            {p.untyped_storage().data_ptr() for p in other.values()}):
        raise ValueError("Actors must start with separate storage and distinct adapters")
    # https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html#torch.nn.Module.register_parameter
    for name in bases:
        module,_,attr = name.rpartition(".")
        final.get_submodule(module).register_parameter(attr,first[name])
    # Tensor identity is a stronger postcondition than an estimate from the device allocator.
    for name,q in final.named_parameters(remove_duplicate=False):
        if q is not (other[name] if ".lora_" in name else first[name]):
            raise ValueError("Inconsistent frozen parameter binding")
    return {"tensors":len(bases),"bytes":sum(first[k].nbytes for k in bases),
            "independent_lora":adapters}
