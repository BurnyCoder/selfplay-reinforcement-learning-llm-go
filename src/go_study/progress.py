"""Export selected counts and device measurements without revealing game outcomes.

The timing rule in reports/preregistration.md uses only complete groups. These
observations never enter the choice of board, training volume, or study metric.
"""
import math
import re
from datetime import datetime

from .records import read_json, write_json
from .registry import DESIGN, LOGS, RESULTS

HISTORY = RESULTS/"progress.json"
HARDWARE = ("elapsed_s","cpu_percent","ram_gib","rss_gib","gpu_percent","vram_mib","gpu_w","gpu_wh")


def snapshot(live):
    """Allowlist individual fields. In particular never publish partial scores or journal errors."""
    start = live["starting"]
    cfg,phase = start["settings"],start["phase"]
    job = cfg["job"]
    rid = job["run_id"]
    suffix = "-evaluation" if phase=="evaluation" else ""
    if (phase not in ("evaluation","training") or not re.fullmatch(r"[a-zA-Z0-9-]+",rid)
            or rid+suffix!=live["run_id"] or job["start"] not in ("post","base","random")):
        raise ValueError("Unexpected journal identity")
    move, saved = live.get("move",{}),live.get("checkpoint",{})
    finished = max(live.get("block",{}).get("block",0),saved.get("block",1)-1,
                   live.get("resumed",{}).get("block",1)-1)
    block = min(cfg["blocks"],finished+1)
    collected = live.get("collected",{})
    matches = live.get("matches",{})
    resources = live["resources"]
    # psutil.readthedocs.io/stable and docs.nvidia.com/deploy/nvml-api/latest
    # describe whole-device and host readings, which include unrelated workloads.
    metrics = {k:resources[k] for k in HARDWARE if k in resources}
    metrics["peak_mib"] = resources.get("peaks",{}).get("vram_mib")
    updates = max(live.get("update",{}).get("step",0),saved.get("updates",0),
                  live.get("resumed",{}).get("updates",0))
    state = ("paused" if "paused" in live else "stopped with error" if "error" in live
             else "finished" if "verified" in live
             or (phase=="evaluation" and "complete" in live) else "verifying" if "complete" in live
             else "in progress")
    mode = move.get("mode")
    return {"at":live["at"],"id":rid,"phase":phase,"state":state,
            "model":job["start"],"size":cfg["size"],"trials":cfg["trials"],"volume":cfg["volume"],
            "finished":finished,"block":block,"blocks":cfg["blocks"],"updates":updates,
            "positions":collected["positions"] if collected.get("block")==block else 0,
            "mode":mode if mode in ("puct","direct") else None,"completed":matches.get("completed",0),
            "scheduled":matches.get("scheduled"),"resources":metrics}


def capture(source=LOGS/"live.json",path=HISTORY):
    """A repeat read of a single event never adds another observation."""
    row = snapshot(read_json(source))
    items = read_json(path) if path.exists() else []
    if not items or items[-1]!=row:
        if items and datetime.fromisoformat(row["at"])<=datetime.fromisoformat(items[-1]["at"]):
            raise ValueError("Snapshot predates the latest saved observation")
        write_json(path,[*items,row])
    return row


def status_text(row):
    """Past-tense snapshot. Do not imply this is the current state of a remote worker."""
    stamp = row["at"].replace("T"," ")[:19]+" UTC"
    size = row["size"]
    if row["phase"]=="evaluation":
        detail = f"{(row['mode'] or 'match').upper()} evaluation"
        if row["scheduled"]:
            detail += f", {row['completed']}/{row['scheduled']} games recorded"
    else:
        phase = "timing" if not row["volume"] else "training"
        detail = (f"{phase} with {row['trials']}-simulation search, {row['finished']}/{row['blocks']} "
                  f"blocks saved, {row['updates']:,} optimizer updates")
        if row["volume"] and row["finished"]<row["blocks"] and row["positions"]:
            detail += f", {row['positions']:,} positions collected toward {row['volume']:,} in this block"
    return f"{stamp} · {row['id']} · {size}×{size} {detail} · {row['state']}."


def history_text(history):
    """Retain a reproducible running log while keeping full journal and machine paths local."""
    lines = ["| Observation (UTC) | Elapsed min | GPU % | GPU W | GPU Wh | VRAM MiB | Peak MiB | CPU % | RAM GiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in reversed(history):
        m = row["resources"]
        entries = [str(m.get(k)) if m.get(k) is not None else "—" for k in
                   ("gpu_percent","gpu_w","gpu_wh","vram_mib","peak_mib","cpu_percent","ram_gib")]
        lines.append(f"| {status_text(row)} | {m['elapsed_s']/60:.1f} | "+" | ".join(entries)+" |")
    return "\n".join(lines)


def scenarios(volume,groups,blocks=DESIGN["training"]["blocks"]):
    """Repeat each observed group separately. Include the last, sometimes surplus, game batch."""
    return [blocks*math.ceil(volume/g["positions"])*g["seconds"] for g in groups]
