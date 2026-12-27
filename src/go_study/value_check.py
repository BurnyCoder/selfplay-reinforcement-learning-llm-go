"""Check both sides' pre-update predictions on complete, replayed development games.

The prespecified *exploratory* calculation and its limitations are in
reports/reviews/10-development-values.md. No study data or model calls.
"""
import math
from collections import Counter
from dataclasses import asdict
from statistics import fmean

import numpy as np

from .calibration import development
from .go import State, coordinate, replay, verify_replay
from .records import read_json, write_json
from .registry import DESIGN, LOCAL, RESULTS, digest
from .root_visits import DEPTH, inspect

PILOT = development("post","A",1,"pilot")
RESULT = RESULTS/"checks"/"pilot-values.json"


def root_mean(d):
    """Include the original network prediction once. Q is signed for the mover already.

    Compare search.backup and https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/search.py#L248-L256
    The caller has already checked the full visit count, chosen action and legal support.
    """
    v,visits,q = d["value"],np.asarray(d["visits"]),np.asarray(d["q"])
    if (not -1<=v<=1 or q.shape!=visits.shape or not (np.abs(q)<=1).all()
            or q[visits==0].any()):
        raise ValueError("Invalid root or backed-up value")
    # Use a fixed summation order for verification across BLAS implementations.
    return math.fsum([v,*(visits*q)])/(1+int(visits.sum()))


def block_errors(games):
    """One weight per game, including draws and immediate pass endings."""
    wins = Counter(g["winner"] for g in games)
    lengths = [len(g["moves"]) for g in games]
    zero = 1-wins[0]/len(games)
    # Within each game the squared error of a color constant is the same at every ply.
    color = zero-((wins[1]-wins[-1])/len(games))**2
    errors = {group:{"network":[],"search":[]} for group in ("opening","all")}
    for g in games:
        score = verify_replay(g["size"],g["moves"])
        if (score!=g["margin"] or np.sign(score)!=g["winner"]
                or len(g["decisions"])!=len(g["moves"])):
            raise ValueError("Inconsistent game or outcome")
        raw,backed = [],[]
        for ply,d in enumerate(g["decisions"]):
            z = g["winner"] if ply%2==0 else -g["winner"]
            raw.append((d["value"]-z)**2)
            backed.append((root_mean(d)-z)**2)
        for key,values in (("network",raw),("search",backed)):
            errors["all"][key].append(fmean(values))
            errors["opening"][key].append(fmean(values[:DEPTH]))
    return {"black":wins[1],"white":wins[-1],"draws":wins[0],"games":len(games),
            "two_pass_games":lengths.count(2),"positions":sum(lengths),
            "opening_positions":sum(min(DEPTH,n) for n in lengths),"zero":zero,"color":color,
            **{group:{k:fmean(v) for k,v in pair.items()} for group,pair in errors.items()}}


def first_win(game,color=None,*,candidates=None):
    """Stop at the earliest winning second pass for either side or a specified player.

    The recorded history is still exact until this choice. No downstream predictions
    are needed because the replacement move is terminal under the registered rules.
    """
    moves,n = game["moves"],game["size"]
    if candidates is None:
        candidates = (replay(n,moves[:i]) for i in range(1,len(moves)) if moves[i-1]==n*n)
    for s in candidates:
        if color is not None and s.turn!=color:
            continue
        end = s.play(s.pass_move)
        if end.winner==s.turn:
            i = len(s.moves)
            if verify_replay(n,end.moves)!=end.margin:
                raise ValueError("Counterfactual terminal score mismatch")
            result = {-1:"loss",0:"draw",1:"delayed"}[s.turn*game["winner"]]
            return i,end.margin,("taken" if moves[i]==s.pass_move else result)
    return None


def example(game,opportunity):
    """Show the first missed opportunity, even if the player eventually won anyway."""
    i,margin,outcome = opportunity
    n,move = game["size"],game["moves"][i]
    s = replay(n,game["moves"][:i])
    d = game["decisions"][i]
    return {"id":game["id"],"ply":i+1,"turn":s.turn,"prompt":s.prompt,"legal":len(d["legal"]),
            "actual":coordinate(n,move),"actual_visits":d["visits"][move],"value":d["value"],
            "pass_visits":d["visits"][-1],"pass_prior":d["policy"][-1],"pass_margin":margin,
            "margin":game["margin"],"outcome":outcome}


def pass_counts(games):
    """Test every terminal edge at a root after a pass. Include opportunities never visited.

    Rules 8–10 of https://tromp.github.io/go.html plus the protocol's board size and komi.
    A second pass changes the side to play. The edge must report the result for its parent.
    """
    totals = {k:{"opportunities":0,"visited":0,"played":0,"forced":0} for k in ("win","draw","loss")}
    draws = set()
    first = {k:0 for k in ("none","taken","delayed","draw","loss")}
    missed = None
    for game in games:
        s = State(game["size"])
        candidates = []
        for move,d in zip(game["moves"],game["decisions"],strict=True):
            if s.moves and s.moves[-1]==s.pass_move:
                candidates.append(s)
                z = s.turn*s.play(s.pass_move).winner
                row = totals[{-1:"loss",0:"draw",1:"win"}[z]]
                row["opportunities"] += 1
                row["played"] += move==s.pass_move
                row["forced"] += len(d["legal"])==1
                if d["visits"][s.pass_move]:
                    if d["q"][s.pass_move]!=z:
                        raise ValueError("Wrong terminal pass outcome")
                    row["visited"] += 1
            s = s.play(move)
        win = first_win(game,candidates=candidates)
        first[win[2] if win else "none"] += 1
        if win and win[2]!="taken" and missed is None:
            missed = example(game,win)
        if s.winner==0:
            draws.add(s.stones)
    if sum(r["played"] for r in totals.values())!=len(games):
        raise ValueError("Incomplete terminal choices")
    return {**totals,"distinct_draw_boards":len(draws),"first":first,"example":missed}


def measure(games):
    """Combine the original question with the explicitly post hoc pass audit."""
    return {**block_errors(games),"passes":pass_counts(games)}


def completed(folder):
    """The runner writes timing records atomically *after* completing the checkpoint."""
    cfg = read_json(folder/"config.json")
    if cfg["job"]!=asdict(PILOT) or cfg["trials"]!=DESIGN["search"]["simulations"]:
        raise ValueError("Expected the post-trained pilot")
    files = sorted(folder.glob("timing-*.json"))
    rows = [read_json(p) for p in files]
    if (not 0<len(rows)<=cfg["blocks"] or any(
            row["source"]!="pure" or row["block"]!=i or files[i-1].name!=f"timing-{i:02d}.json"
            for i,row in enumerate(rows,1))):
        raise ValueError("Expected consecutive completed pure blocks")
    return {"config":cfg,"training":{"blocks":rows}}


def run(folder=None):
    """An external folder triggers a strictly read-only comparison with the published results."""
    base = folder or LOCAL/PILOT.run_id
    record = completed(base)
    result = inspect(base,record,measure=measure)
    # Pin only files used in the calculation. The active block has no timing record yet.
    result["metadata"] = {"config.json":digest(base/"config.json")}
    for b in record["training"]["blocks"]:
        label = f"{b['block']:02d}"
        result["metadata"][f"timing-{label}.json"] = digest(base/f"timing-{label}.json")
        result["metadata"][f"blocks/{label}.selection.json"] = b["selection_sha256"]
    if folder is not None:
        if result!=read_json(RESULT):
            raise ValueError("Value errors differ from the published comparison")
    else:
        if RESULT.exists():
            saved = read_json(RESULT)
            prior = saved["blocks"]
            if (result["blocks"][:len(prior)]!=prior or
                    not saved.get("metadata",{}).items()<=result["metadata"].items()):
                raise ValueError("Earlier value comparison changed")
        write_json(RESULT,result)
    return result
