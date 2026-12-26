"""Make the board choice a pure function of blinded timing counts only."""
import math
from dataclasses import replace

from .registry import DESIGN, jobs


def development(start, arm, index, label):
    """Clone a design, never a trained state. Development receipts cannot satisfy a study job."""
    template = next(j for j in jobs() if j.start == start and j.arm == arm)
    seed = DESIGN["development"][index]
    return replace(template, number=0, band=0, seed=seed, seed_index=0, parent_games="",
                   run_id=f"dev-{label}-{start}-{arm}-{index+1:02d}", endpoint_games=0, interim_games=0)


def budget(by_size):
    """Return None if the required next timed group is missing. The fallback always finishes."""
    cfg = DESIGN["calibration"]
    batch = DESIGN["training"]["batch"]
    for size in cfg["boards"]:
        if size not in by_size:
            return None
        rows = by_size[size]
        if len(rows) != cfg["groups"] or any(
            x["seconds"] <= 0 or not math.isfinite(x["seconds"]) or x["examples"] < 0
            or x["examples"] % batch for x in rows
        ):
            raise ValueError("Invalid timed groups")
        projection = max(x["seconds"] for x in rows) * DESIGN["training"]["blocks"]
        if projection <= cfg["hours"]*3600 or size == cfg["boards"][-1]:
            rate = min(x["examples"]/x["seconds"] for x in rows)
            return size, batch * max(1, math.floor(rate*cfg["block_seconds"]/batch))
    raise RuntimeError("No candidate board")


def synchronize():
    """https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html"""
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
