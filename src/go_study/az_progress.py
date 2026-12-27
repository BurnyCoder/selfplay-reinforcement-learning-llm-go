"""Read the latest validated training boundary, without disclosing any learner labels."""
from datetime import datetime

from .go import verify_replay
from .records import Snapshots
from .registry import DATA, stable_seed
from .verbal import DIGIT_RUN, NAME, TERMINAL_RUN


def coverage(games,trials):
    """Distinguish finished games from answers, traversals and decisions still waiting for labels."""
    complete = usable = decisions = 0
    processed = set()
    for g in games:
        end = g["moves"][-2:]==[g["size"]**2]*2
        if g["id"] in processed or end!=("winner" in g):
            raise ValueError("Duplicate or incomplete training game")
        processed.add(g["id"])
        margin = verify_replay(g["size"],g["moves"],require_terminal=end)
        if end:
            if margin!=g["margin"] or g["winner"]!=(margin>0)-(margin<0):
                raise ValueError("Wrong saved terminal result")
            complete += 1
            usable += len(g["moves"])
        for move,d in zip(g["moves"],g["decisions"],strict=True):
            if (sum(d["visits"])!=trials or not d["visits"][move] or d["text"]["stop"]!="eos"):
                raise ValueError("An unsearched or unfinished response cannot count as a played turn")
            decisions += 1
    return {"games":len(processed),"complete":complete,"decisions":decisions,
            "simulations":decisions*trials,"usable":usable}


def attach(row,settings):
    """Reuse weights-only CPU recovery checks. Never infer counts from a later checkpoint."""
    if (row["id"] not in (NAME,DIGIT_RUN,TERMINAL_RUN) or row["phase"]!="training"
            or row["state"] not in ("in progress","paused")):
        return
    snapshots = Snapshots(DATA/"runs"/row["id"]/"recovery",str(stable_seed("train-v1",settings)))
    saved = snapshots.restore()
    if not saved:
        return
    p,slot = saved["progress"],snapshots.valid
    if (p["phase"]!="collect" or p["block"]!=row["block"]
            or datetime.fromisoformat(slot["at"])>datetime.fromisoformat(row["at"])):
        return
    counts = coverage(p["games"]+p["active"],row["trials"])
    if counts["games"]:
        row["selfplay"] = dict(counts,at=slot["at"],sha256=slot["sha256"])


def render(counts,brief):
    """The latest completed decision and the disk recovery boundary can differ in time."""
    text = (f" At the {counts['at'][11:19]} UTC save for this block, {counts['complete']}/{counts['games']} "
            f"games had ended, with {counts['decisions']:,} moves and {counts['simulations']:,} simulations "
            "across all started games.")
    if not brief:
        text += (f" Completed games supplied {counts['usable']:,} signed training targets. Each batch must "
                 "finish before updates, even after reaching the position minimum.")
    return text

def process_totals(history,run,*,interrupted=()):
    """Count distinct pauses, verified pre-interruption samples and the last reading once."""
    rows = [r for r in history if r["id"]==run and r["phase"]=="training"]
    if not rows or any(r["state"]=="stopped with error" for r in rows):
        return None
    samples = [r for r in rows[:-1] if r["state"]=="paused" or r["at"] in interrupted]+[rows[-1]]
    if len(samples)<2:
        return None
    ends = [datetime.fromisoformat(r["at"]) for r in samples]
    meters = [r["resources"] for r in samples]
    if any((ends[i]-ends[i-1]).total_seconds()<meters[i]["elapsed_s"] for i in range(1,len(samples))):
        return None
    def aggregate(key,op):
        values = [m.get(key) for m in meters]
        return None if None in values else op(values)
    return {"at":samples[-1]["at"],"intervals":len(samples),"seconds":aggregate("elapsed_s",sum),
            "gpu_wh":aggregate("gpu_wh",sum),"peak_mib":aggregate("peak_mib",max)}


def cost_note(data):
    """Report estimates over the observed device intervals. Do not equate this to wall time."""
    wh = f"{data['gpu_wh']:.2f} Wh" if data["gpu_wh"] is not None else "unavailable"
    peak = f"{data['peak_mib']:,.0f} MiB" if data["peak_mib"] is not None else "unavailable"
    return (f"Across {data['intervals']} recorded training intervals through {data['at'][:10]} "
            f"{data['at'][11:19]} UTC, the meter covered {data['seconds']/3600:.2f} hours. "
            f"Estimated whole-GPU energy was {wh} and sampled peak VRAM was {peak}. "
            "These readings include other GPU use and exclude CPU power and gaps between processes.")
