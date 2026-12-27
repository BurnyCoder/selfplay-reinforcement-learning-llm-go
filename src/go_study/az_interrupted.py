"""Account for the retired prompt with an output cutoff. Never feed these positions to replay."""
import numpy as np

from .go import State, coordinate, verify_replay
from .registry import RESULTS
from .verbal import NAME

FILE = RESULTS/"checks"/"language-cap.json"


def describe(row):
    """Count all committed roots including unfinished games. Exclude every partial training block."""
    cfg = row["config"]
    if (row["updates"]!=0 or row["id"]==NAME or row["id"]!=cfg["job"]["run_id"]
            or len(row["games"])!=cfg["parallel"]):
        raise ValueError("Unexpected stopped checkpoint")
    count = completed = hit = 0
    for g in row["games"]:
        state = State(cfg["size"])
        for move,d in zip(g["moves"],g["decisions"],strict=True):
            v = np.asarray(d["visits"])
            r = d["text"]
            if (not state.legal[move] or v[move]<=0 or v.sum()!=cfg["trials"] or v[~state.legal].any()
                    or not np.array_equal(v/cfg["trials"],d["target"]) or g["actor_block"]!=0
                    or r["stop"] not in ("limit","period") or len(r["tokens"])>row["cap"]
                    or (r["stop"]=="limit" and len(r["tokens"])!=row["cap"])):
                raise ValueError("Invalid stopped decision")
            count += 1
            hit += int(r["stop"]=="limit")
            state = state.play(move)
        if state.done:
            if verify_replay(cfg["size"],g["moves"])!=g["margin"] or state.winner!=g["winner"]:
                raise ValueError("Inconsistent terminal state")
            completed += 1
        elif "winner" in g:
            raise ValueError("Scored an unfinished game")
    first = row["games"][0]
    d, m = first["decisions"][0], first["moves"][0]
    point = coordinate(cfg["size"],m)
    total = len(row["games"])
    summary = (f"The stopped {row['cap']}-token run reached the cutoff on {hit}/{count} root explanations. "
               f"{completed}/{total} self-play games finished before the pause, with {row['updates']} optimizer updates. "
               f"On the first empty board, Qwen gave pass {d['policy'][-1]:.1%} and {point} {d['policy'][m]:.1%}. "
               f"Search visited them {d['visits'][-1]} and {d['visits'][m]} times in {sum(d['visits'])} traversals. "
               f"Self-play sampled {point}. These games are excluded from later training.")
    return {"id":row["id"],"count":count,"hit":hit,"started":total,"completed":completed,
            "summary":summary,"reason":d["text"]["reason"],"resources":row["resources"]}


def write(result,folder):
    """Retain the original experiment directory with its own status, time and input link."""
    from .reports import resources, save

    reason = result["reason"]
    summary = result["summary"]
    data = "[Saved game prefixes and complete model outputs](../../../results/checks/language-cap.json)"
    detail = resources({"id":result["id"],"resources":result["resources"]})
    save(folder/"experiment.md",f"""# Interrupted language player with a fixed cutoff

{summary}

First root output, copied through the cutoff, `{reason}`. {data} · [Original protocol](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/6842c5f/reports/language-protocol.md).

The controlled pause took effect at a saved turn. Elapsed time was {result["resources"]["elapsed_s"]:.1f} seconds. {detail}

There is no trained checkpoint or head-to-head score. The [replacement](../../language-protocol.md) starts independently.
""")
    save(folder/"learnings.md",f"""# Why the stopping rule changed

{summary}

The first answer ends in the middle of a sentence. {data}. The replacement preserves every generated word until Qwen ends its message. It also removes the letter mask and the instruction to be brief. The combined changes preclude attributing future differences to the length rule alone.
""")
