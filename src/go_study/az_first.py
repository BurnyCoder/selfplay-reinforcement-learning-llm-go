"""Verify the interim checkpoint against the completed trajectory without scoring it twice."""
from datetime import datetime
from math import isclose

from .az_report import GIT, identity, link
from .az_tokens import point
from .go import coordinate
from .records import read_json
from .registry import RESULTS
from .verbal import NAME, settings


def path(run):
    """Allow only the predefined language players for the public evidence file."""
    return RESULTS/"checks"/(settings(run)["run"]+"-first.json")


def validate(r,full=None):
    """Match the exact averages, visit replay, sample sizes and weight digests before publication."""
    t,b,tree = r["training"],r["observed"]["blocks"][0],r["tree_replay"]["1"]
    rows = r["microbatches"]
    ids = [key for row in rows for key in row["examples"]]
    if (len(t["blocks"])!=1 or t["blocks"][0]["block"]!=1 or b["block"]!=1
            or len(ids)!=b["examples"] or len(set(ids))!=b["distinct_examples"]
            or r["losses"]["steps"]!=t["updates"] or r["losses"]["examples"]!=len(ids)
            or t["metrics"][-1]["examples"]!=len(ids) or t["examples"]!=len(ids)
            or tree["moves"]!=b["positions"] or tree["simulations"]!=b["visits"]
            or tree["queries"]!=b["evaluations"] or r["exports"]["first"]==r["exports"]["start"]
            # az_depth.tally counts the body of each distinct response once, even on a cache hit.
            or not 0 < tree["inputs"] <= tree["queries"]
            or not 0 <= tree["median_length"] <= tree["maximum_length"]
            or not tree["maximum_length"] <= tree["length_sum"] <= tree["maximum_length"] * tree["inputs"]
            or any(len(x["examples"])!=len(x["lengths"]) or not x["lengths"] or
                   min(x["lengths"])<0 or max(x["lengths"])>b["longest"] or x["at"]<x["previous"] for x in rows)):
        raise ValueError("Inconsistent first-block evidence")
    if full is None:
        return
    # The following block uses a different actor. Its rollouts cannot replace earlier measurements.
    if (identity(r)!=identity(full) or b!=full["observed"]["blocks"][0]
            or tree!=full["tree_replay"]["1"] or t["blocks"][0]!=full["training"]["blocks"][0]
            or t["metrics"]!=[m for m in full["training"]["metrics"] if m["block"]==1]
            or any(full["reload"]["exports"][k]!=v for k,v in r["exports"].items())):
        raise ValueError("The first language block changed after publication")
    for group,metrics in r["changes"].items():
        result = full["audit"]["changes"]["first"][group]
        if any(not isclose(v,result[k],rel_tol=1e-12) for k,v in metrics.items()):
            raise ValueError("Different first adapter")


def reconcile(full,raw,spec,codec):
    """Public verification also checks every sampled ID, response length and illustrated example."""
    from dataclasses import replace

    from .audit import examples
    from .az_run import inspect_training

    source = path(identity(full))
    if not source.exists():
        return
    r = read_json(source)
    validate(r,full)
    draws = examples(raw,1,r["training"]["blocks"][0])
    timing = [(k,n) for row in r["microbatches"] for k,n in zip(row["examples"],row["lengths"],strict=True)]
    if (timing!=[(x["id"],len(x["prompt"]["tokens"])-1) for x in draws] or
            inspect_training(replace(spec,blocks=1),raw,codec,r["training"])!=r["observed"]):
        raise ValueError("First training inputs or example boards differ")


def occupied(r):
    """Check a concrete factual error identified after reading the two consecutive answers."""
    a,b = (r["observed"]["examples"][str(i)] for i in (1,-1))
    m = a["move"]
    row,col = divmod(m,9)
    token = point(m)
    expected = [list(line) for line in a["board"]]
    if m==81 or expected[8-row][col]!=".":
        raise ValueError("Expected an empty intersection")
    expected[8-row][col] = "O"
    if (identity(r)!=NAME or a["game"]!=b["game"] or a["ply"]+1!=b["ply"] or (a["turn"],b["turn"])!=(-1,1)
            or ["".join(line) for line in expected]!=b["board"] or a["action"]!=coordinate(9,m)
            or f"I want to play **{token}**." not in b["reason"] or b["policy"][m] or b["visits"][m]
            or not b["visits"][b["move"]] or b["action"]!=coordinate(9,b["move"])):
        raise ValueError("Board evidence does not support the occupied-point example")
    return (f"White played {a['action']} ({token}) on turn {a['ply']}. On the next turn Black wrote "
            f"“I want to play {token}.” White already occupied that point. The legal mask gave it zero "
            f"probability and search never visited it. Black’s highest legal prior was {b['favorite']}. "
            f"MCTS played {b['action']}. White eventually won. The result cannot tell us whether either "
            "explanation helped.")


def summary(r):
    """Report searches, natural lengths and the constant-value check on the same recorded turns."""
    b,tree = r["observed"]["blocks"][0],r["tree_replay"]["1"]
    steps = r["training"]["updates"]
    a = r["changes"]["adapters"]
    return (f"Block one used the starting player. It played {b['games']} games and searched {b['positions']:,} "
            f"turns with {tree['simulations']:,} simulations. Replies to {tree['inputs']:,} distinct root and leaf "
            f"prompts, counted once each, contained {tree['length_sum']:,} tokens, median {tree['median_length']:,g}, longest "
            f"{tree['maximum_length']:,}, excluding end markers. Qwen favored the mover on "
            f"{round(b['favored']*b['positions'])}/{b['positions']} turns. Mean squared error on the final result "
            f"was {b['network_error']:.3f} for the network, {b['search_error']:.3f} for the average search return "
            f"and {b['zero_error']:.3f} for a constant zero prediction. Then {steps} AdamW steps on "
            f"{b['examples']} replay draws ({b['distinct_examples']} distinct turns) changed "
            f"{a['changed']}/{a['modules']} LoRA modules. This verifies an update. Strength needs separate games.")


def time_note(r):
    """Report CPU event gaps, which include scheduling, memory transfers and journal overhead."""
    batches = r["microbatches"]
    lengths = sorted({n for x in batches for n in x["lengths"]},reverse=True)[:2]
    gaps = [(max(x["lengths"]),(datetime.fromisoformat(x["at"])-datetime.fromisoformat(x["previous"])).total_seconds())
            for x in batches]
    longest = [s for n,s in gaps if n in lengths]
    bound = max(r["losses"]["maximum_error"].values())
    return (f"Retained first block time was {r['training']['seconds']/60:.2f} min. The {len(longest)} small batches "
            f"containing either of the two longest sampled response lengths ({' and '.join(f'{v:,}' for v in lengths)} "
            f"tokens) accounted for {sum(longest):.1f} of {sum(s for _,s in gaps):.1f} seconds "
            f"({sum(longest)/sum(s for _,s in gaps):.1%}) across {len(batches)} recorded intervals before a batch "
            "log entry. These elapsed times include overhead and do not isolate kernel time. The largest observed "
            f"absolute discrepancy in the CPU loss replay was about {bound:.3g}.")


def surface(run,full):
    """Use only the public measurements on the site. Leave the interval log in the raw evidence."""
    r = read_json(path(run))
    validate(r,full)
    return {**{k:r[k] for k in ("at","training","observed","tree_replay","changes")},
            "summary":summary(r),"timing":time_note(r),"case":occupied(r) if run==NAME else None}


def brief(r,*,complete=False):
    """Keep the original observations accessible after final evaluation replaces the interim curves."""
    from .az_report import example

    run = identity(r)
    parts = [summary(r),(f"[Block record]({GIT}/blob/main/results/checks/{path(run).name}) · "
             f"[Checks and timing]({link(run)}#first-block)")]
    if not complete:
        parts.append(f"![First block training losses and replay rewards](docs/assets/training-{run}.png)")
    if run==NAME:
        parts += [occupied(r),f"![White occupies G3, then Black recommends it](docs/assets/first-{run}.png)"]
        # The two unabridged answers are shown in order, even after new results become available.
        details = "\n\n".join(example(r["observed"]["examples"][k]) for k in ("1","-1"))
        parts.append("<details><summary>Read both starting-player answers</summary>\n\n"+details+"\n\n</details>")
    return "\n\n".join(parts)
