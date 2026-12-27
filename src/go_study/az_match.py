"""Paired, searched matches for the primary player. See reports/language-protocol.md."""
from collections import Counter
from dataclasses import asdict
from itertools import chain

import numpy as np

from .az_diagnostics import root_stats, terminal_edge
from .az_model import verify_decision
from .az_passes import add_choice
from .evaluation import Evaluator, Opponents, audit_match, overlap
from .go import replay
from .head_to_head import InitialPlayer
from .openings import bank
from .records import read_json, read_lines, write_json, write_lines
from .registry import DESIGN, digest, stable_seed
from .verbal import CFG, NAME, NUMBERS, TERMINAL_RUN, settings

ORDER = ("primary","repeat","uniform-start","uniform-final")


def bank_for(label,run=NAME):
    """Use the next nonoverlapping bank after the test and development families."""
    n, m = CFG["pairs_per_length"], CFG["uniform_pairs_per_length"]
    start, stop = {"primary":(0,n),"repeat":(n,2*n),"uniform":(2*n,2*n+m)}[label]
    seeds = [CFG["opening_seed"]]
    if run==TERMINAL_RUN:
        seeds.append(NUMBERS["opening_seed"])
    if run!=NAME:
        seeds.append(settings(run)["opening_seed"])
    rows = bank(CFG["size"],tuple(seeds))[-1]
    return [h for i,h in enumerate(rows) if start<=i%DESIGN["evaluation"]["per_length"]<stop]


def plan(label,run=NAME):
    """Use the same random streams against the bot at both training checkpoints."""
    opponent = "uniform" if label=="uniform" else "start"
    return [[{"opponent":opponent,"opening_id":i,"opening":list(h),"color":side,"size":CFG["size"],
              "match_seed":stable_seed(settings(run)["opening_seed"],label,h,side)} for i,h in enumerate(bank_for(label,run))]
            for side in (1,-1)]


def batches(label,run):
    """Minigo eval.cc L189–195 runs opposite colors in parallel. Keep the logical order of our plan."""
    sides = plan(label,run)
    # https://github.com/tensorflow/minigo/blob/6d89c202cdceaf449aefc3149ab2110d44f1a6a4/cc/eval.cc#L189-L195
    # The uniform groups each fill half the slots. Primary and repeat fill all slots per color.
    groups = [sides[0]+sides[1]] if label=="uniform" else sides
    if any(len(group)!=settings(run)["parallel"] for group in groups):
        raise ValueError("Incomplete or oversized language evaluation group")
    return groups


def interval(means, width):
    """Percentile interval on pair means. Resample within depth, not across individual games."""
    x = np.asarray(means,dtype=float).reshape(-1,width)
    rng = np.random.default_rng(stable_seed(CFG["opening_seed"],"bootstrap",width))
    indices = rng.integers(width,size=(CFG["bootstrap"],*x.shape))
    draws = x[np.arange(len(x))[:,None],indices].mean(axis=(1,2))
    return np.quantile(draws,[.025,.975]).tolist()


def summary(rows, exclude):
    """Check all color assignments before averaging or excluding paired opening families."""
    sides = [[g for g in rows if g["color"]==side] for side in (1,-1)]
    n = len(rows)//2
    if n*2!=len(rows) or any([g["opening_id"] for g in side]!=list(range(n)) for side in sides):
        raise ValueError("Unpaired colors")
    points = [[g["points"] for g in side if g["opening_id"] not in exclude] for side in sides]
    flat = points[0]+points[1]
    means = np.mean(points,axis=0).tolist() if flat else []
    width = n//len(DESIGN["evaluation"]["lengths"])
    return {"games":len(flat),"points":sum(flat),"wins":flat.count(1),"draws":flat.count(.5),
            "losses":flat.count(0),"black":sum(points[0]),"white":sum(points[1]),"pair_means":means,
            "interval":interval(means,width) if not exclude and means else None}


def qualify(r):
    """Only outright wins count for advancement. The denominator includes all draws."""
    return r["wins"]*2>r["games"]


def panel(key):
    """Return the opening group and checkpoint for one comparison."""
    return ("uniform",key.split("-")[1]) if key.startswith("uniform-") else (key,"final")


def played(spec, folder, key, codec):
    """Verify all data including both players' generated tokens and the actual uniform bot."""
    label, checkpoint = panel(key)
    filepath = folder/(key+".jsonl.zst")
    expected = ((i,g) for i,group in enumerate(batches(label,spec.job.run_id),1) for g in group)
    compact = []
    opponent = "uniform" if label=="uniform" else "start"
    choices = {checkpoint:Counter(),opponent:Counter()}
    for (batch,g),game in zip(expected,read_lines(filepath),strict=True):
        fields = dict(g,batch=batch,mode="alphazero",trials=spec.trials,run_id=spec.job.run_id,checkpoint=checkpoint)
        if any(game[k]!=v for k,v in fields.items()):
            raise ValueError("Wrong language match schedule")
        audit_match(game,verify_opponents=True)
        s = replay(spec.size,g["opening"])
        for move,d in zip(game["moves"][len(s.moves):],game["decisions"],strict=True):
            if d["role"]!="uniform":
                verify_decision(codec,s,d,move,spec.trials,evaluation=True)
                terminal_edge(s,d)
                root_stats(d,s.turn*int(np.sign(game["margin"])))
            # The replay verifier already checked the role, legal actions and exact color.
            actor = checkpoint if d["role"]=="player" else opponent
            add_choice(choices[actor],s,move,d)
            s = s.play(move)
        compact.append({k:game[k] for k in ("color","opening_id","points","moves","margin")})
    training = chain.from_iterable(read_lines(folder/"blocks"/f"{b:02d}.jsonl.zst")
                                   for b in range(1,spec.blocks+1))
    seen = overlap(training,bank_for(label,spec.job.run_id))
    return {"sha256":digest(filepath),"games":compact,"overlap":seen,"scores":summary(compact,[]),
            "sensitivity":summary(compact,seen["families"]),"choices":{a:dict(v) for a,v in choices.items()}}


def difference(reports):
    """Compare final minus start using identical openings and colors against uniform."""
    a,b = (reports["uniform-"+export]["scores"]["pair_means"] for export in ("start","final"))
    delta = np.asarray(b)-np.asarray(a)
    return {"change":float(delta.mean()),"interval":interval(delta,CFG["uniform_pairs_per_length"])}


def matches(spec, space, log, players, weights):
    """Isolate recovery state per comparison. Never open the reserve after a failed screen."""
    if set(players)!={"start","final"} or set(weights)!=set(players) or len(set(weights.values()))!=2:
        raise ValueError("Missing or unchanged comparison player")
    reports = {}
    for key in ORDER:
        if key=="repeat" and not qualify(reports["primary"]["scores"]):
            continue
        label, checkpoint = panel(key)
        groups = batches(label,spec.job.run_id)
        bot = Opponents() if label=="uniform" else InitialPlayer(players["start"],spec.trials)
        bot.mode = "alphazero"
        evaluator = Evaluator(spec,players[checkpoint],bot,log,space)
        evaluator.folder = evaluator.folder/key
        evaluator.header = evaluator.folder/"identity.json"
        evaluator.active = evaluator.folder/"active.jsonl.zst"
        evaluator.scheduled = sum(map(len,groups))
        identity = {"weights":weights,"settings":asdict(spec),"plan":groups,"checkpoint":checkpoint}
        if evaluator.header.exists() and read_json(evaluator.header)!=identity:
            raise ValueError("Changed evaluation inputs on resume")
        write_json(evaluator.header,identity)
        log.emit("comparison",name=key,checkpoint=checkpoint,games=evaluator.scheduled)
        for group in groups:
            evaluator.batch(group,"alphazero",checkpoint,lambda _:None)
        write_lines(space.raw/(key+".jsonl.zst"),chain.from_iterable(
            read_lines(evaluator.folder/f"{b:05d}.jsonl.zst") for b in range(1,len(groups)+1)))
        reports[key] = played(spec,space.raw,key,players[checkpoint].codec)
        write_json(space.raw/(key+".json"),reports[key])
        log.emit("panel",name=key,scores=reports[key]["scores"])
    return reports
