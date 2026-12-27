"""Explain two real choices from the same trained pilot actor, without synthesizing dialogue.

See reports/reviews/22-decisions.md for the post hoc selection and its limits.
"""
import numpy as np

from .go import coordinate, replay, verify_replay
from .records import read_json, read_lines, write_json
from .registry import DESIGN, LOCAL, RESULTS, digest, stable_seed
from .rollout import game_id
from .root_visits import first_action, observe, root_prior
from .value_check import PILOT, first_win

FILE = RESULTS/"checks"/"decisions.json"
BLOCK = 2  # The first self-play block generated *after* learning. The initial weights made block one.
TRIALS = DESIGN["search"]["simulations"]


def describe(g):
    """Check the history, action, root statistics and the exact alternative terminal outcome."""
    n,i = g["size"],g["ply"]
    moves,d = g["moves"],g["decision"]
    if (g["actor_block"]!=BLOCK-1 or g["id"]!=game_id(PILOT,BLOCK,g["index"])
            or not 0<i<len(moves) or moves[i-1]!=n*n or g["margin"]!=verify_replay(n,moves)
            or np.sign(g["margin"])!=g["winner"]):
        raise ValueError("Wrong actor, pass opportunity or outcome")
    s = replay(n,moves[:i])
    action,stop = moves[i],s.pass_move
    alt = s.play(stop)
    seed = stable_seed(PILOT.seed,PILOT.start,"self-play",BLOCK,g["index"],i)
    observe(s,action,d,seed,TRIALS)
    if (verify_replay(n,alt.moves)!=alt.margin or alt.winner!=s.turn
            or d["visits"][stop] and d["q"][stop]!=1):
        raise ValueError("Wrong value for terminal pass")
    legal,mixed,_ = root_prior(d,seed)
    prior = int(np.argmax(d["policy"]))
    first = first_action(d,seed)
    # Do not present an unvisited edge's zero-initialized Q as a value estimate.
    table = []
    for move in dict.fromkeys((prior,action,stop)):
        visits = d["visits"][move]
        table.append({"name":coordinate(n,move),"prior":d["policy"][move],
                      "mixed":float(mixed[d["legal"].index(move)]),"visits":visits,
                      "q":d["q"][move] if visits else None})
    return {"id":g["id"],"ply":i+1,"side":"Black" if s.turn==1 else "White","board":list(s.rows),
            "legal":len(legal),"prompt":s.prompt,"value":d["value"],"move":action,
            "prior":coordinate(n,prior),"first":coordinate(n,first),"played":coordinate(n,action),
            "table":table,"finish":alt.margin*s.turn,"actual":g["margin"]*s.turn,
            "continuation":[coordinate(n,m) for m in moves[i:]]}


def extract(folder,run):
    """Select the first qualifying example per outcome in archive order. Never choose by margin."""
    block = run["training"]["blocks"][BLOCK-1]
    src = folder/"blocks"/f"{BLOCK:02d}.jsonl.zst"
    if digest(src)!=block["raw_sha256"]:
        raise ValueError("Wrong pilot block")
    found,counts = {},{"taken":0,"loss":0}
    for g in read_lines(src):
        chance = first_win(g)
        if chance is None:
            continue
        i,_,kind = chance
        d,move = g["decisions"][i],g["moves"][i]
        if (kind not in counts or len(d["legal"])<=1 or move==np.argmax(d["policy"])
                or d["visits"][move]!=max(d["visits"])):
            continue
        counts[kind] += 1
        if kind not in found:
            row = {k:g[k] for k in ("id","size","index","moves","actor_block","winner","margin")}
            found[kind] = dict(row,ply=i,decision=d)
    return {"run_id":PILOT.run_id,"sha256":block["raw_sha256"],"trials":TRIALS,"eligible":counts,
            "examples":[found[k] for k in counts]}


def check(d):
    """Relate both decisions to the first export. Do not mix with the later head-to-head matches."""
    run = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    block = run["training"]["blocks"][BLOCK-1]
    if (d["run_id"]!=PILOT.run_id or d["sha256"]!=block["raw_sha256"] or d["trials"]!=TRIALS
            or block["source"]!="pure" or run["config"]["trials"]!=TRIALS or not run["reload"]["matched"]):
        raise ValueError("Not the published pilot")
    win,miss = map(describe,d["examples"])
    if (win["played"]!="pass" or win["actual"]!=win["finish"] or miss["actual"]>=0
            or any(r["first"]!=r["played"] or r["prior"]==r["played"]
                   or r["table"][1]["visits"]!=TRIALS for r in (win,miss))):
        raise ValueError("Unexpected examples")
    return [win,miss]


def run(folder=None):
    """Download only the relevant block for a fully read-only external verification."""
    record = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    d = extract(folder or LOCAL/PILOT.run_id,record)
    check(d)
    if folder is None:
        write_json(FILE,d)
    elif read_json(FILE)!=d:
        raise ValueError("Published examples differ from the actual searches")
    return d["eligible"]
