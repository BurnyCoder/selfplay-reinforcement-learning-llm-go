"""Post hoc comparison to a one-traversal PUCT search at the same recorded root.

See reports/reviews/05-search-diagnostics.md. Never use these counts to alter
training, simulation budgets, model selection or the confirmatory test.
"""
import math
from collections import Counter

import numpy as np

from .go import State
from .records import read_json, read_lines, write_json
from .registry import DESIGN, LOCAL, RESULTS, Job, digest, stable_seed
from .rollout import game_id, select_games
from .search import tied_max

CFG = DESIGN["search"]
DEPTH = max(DESIGN["evaluation"]["lengths"])


def root_prior(d,seed):
    """At an unvisited root the exploitation term is zero and all bonus denominators are one.

    Reconstruct the training draw from rollout.py without calling the original network.
    https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/action_selection.py#L65-L82
    """
    legal = np.asarray(d["legal"])
    prior = np.asarray(d["policy"],dtype=np.float64)[legal]
    rng = np.random.default_rng(seed)
    noise = rng.dirichlet(np.full(len(legal),CFG["concentration"]/len(legal)))
    weight = CFG["noise_fraction"]
    mixed = (1-weight)*prior+weight*noise
    return legal,mixed,rng


def first_action(d,seed):
    """Retain the scalar multiplier because floating-point ties must match the original."""
    legal,mixed,rng = root_prior(d,seed)
    bonus = CFG["pb_init"]+math.log1p(2/CFG["pb_base"])
    return int(legal[tied_max(bonus*mixed,rng)])


def observe(state,move,d,seed,trials):
    """One unit is one actual decision. Keep forced moves out of the exploration denominator."""
    legal = state.legal
    if d["source"]!="pure" or d["legal"]!=np.flatnonzero(legal).tolist() or not legal[move]:
        raise ValueError("Wrong provenance or available moves")
    counts = np.asarray(d["visits"])
    prior = np.asarray(d["policy"])
    if (counts.shape!=legal.shape or counts.dtype.kind not in "iu" or counts.sum()!=trials
            or counts[move]<=0 or (counts<0).any() or counts[~legal].any()
            or prior.shape!=legal.shape or prior[~legal].any() or (prior<0).any()
            or not math.isclose(float(prior.sum()),1,rel_tol=0,abs_tol=1e-10)
            or not np.array_equal(counts/trials,d["target"]) or not 1<=d["evaluations"]<=1+trials):
        raise ValueError("Inconsistent visit target, policy or traversal count")
    first = first_action(d,seed)
    if counts[first]==0:
        raise ValueError("The reconstructed first traversal is absent")
    choices = int(len(d["legal"])>1)
    return {"roots":1,"choices":choices,"terminal":1+trials-d["evaluations"],
            "same_target":choices*int(counts[first]==trials),
            "different_action":choices*int(move!=first),
            "mass_elsewhere":choices*(1-int(counts[first])/trials),
            "visited":choices*int(np.count_nonzero(counts)),"legal":choices*len(d["legal"])}


def inspect(folder,record,measure=None,*,selected_measure=None):
    """Bind the calculation to the exact public trajectory and selected training sample."""
    cfg = record["config"]
    job = Job(**cfg["job"])
    if job.search!="puct":
        raise ValueError("This diagnostic requires ordinary PUCT search")
    rows = []
    for b,block in enumerate(record["training"]["blocks"],1):
        if block["source"]!="pure":
            continue
        path = folder/"blocks"/f"{b:02d}.jsonl.zst"
        selection = folder/"blocks"/f"{b:02d}.selection.json"
        if digest(path)!=block["raw_sha256"] or digest(selection)!=block["selection_sha256"]:
            raise ValueError("Different game or selection file")
        games = list(read_lines(path))
        order = read_json(selection)
        if order!=select_games(games,block["examples"],job.seed,b):
            raise ValueError("Unexpected selection")
        selected = set(order)
        total,opening,training = Counter(),Counter(),Counter()
        for i,game in enumerate(games):
            if (game["id"]!=game_id(job,b,i) or game["index"]!=i or game["source"]!="pure"
                    or game["search"]!="puct" or game["actor_block"]!=b-1 or game["size"]!=cfg["size"]):
                raise ValueError("Different actor or game stream")
            state = State(cfg["size"])
            for ply,(move,d) in enumerate(zip(game["moves"],game["decisions"],strict=True)):
                seed = stable_seed(job.seed,job.start,"self-play",b,i,ply)
                counts = observe(state,move,d,seed,cfg["trials"])
                total.update(counts)
                if ply<DEPTH:
                    opening.update(counts)
                if f"{game['id']}/{ply}" in selected:
                    training.update(counts)
                state = state.play(move)
            if state.winner!=game["winner"] or state.margin!=game["margin"]:
                raise ValueError("Different terminal outcome")
        predicted = total["roots"]*(cfg["trials"]+1)-total["terminal"]
        if (len(games)!=block["games"] or total["roots"]!=block["positions"]
                or training["roots"]!=block["examples"] or predicted!=block["evaluations"]):
            raise ValueError("Incomplete decision record")
        # Optional analyses receive only complete, replayed and checksum-verified games.
        if selected_measure is not None:
            rows.append({"block":b,"sha256":block["raw_sha256"],"selection":block["selection_sha256"],
                         **selected_measure(games,selected)})
        elif measure is not None:
            rows.append({"block":b,"sha256":block["raw_sha256"],**measure(games)})
        else:
            rows.append({"block":b,"sha256":block["raw_sha256"],"all":dict(total),
                         "opening":dict(opening),"selected":dict(training)})
    return {"run_id":job.run_id,"trials":cfg["trials"],"opening_plies":DEPTH,"blocks":rows}


def run(run_id,folder=None):
    """Local assembly saves the computed observations. External verification is read-only."""
    record = read_json(RESULTS/"runs"/f"{run_id}.json")
    result = inspect(folder or LOCAL/run_id,record)
    target = RESULTS/"search"/f"{run_id}.json"
    if result["run_id"]!=run_id:
        raise ValueError("Different run ID")
    job = Job(**record["config"]["job"])
    if job.band==0 and job.start=="post" and job.arm=="A":
        from .opening_search import replay

        result["early"] = replay(folder or LOCAL/run_id,record,result,extract=folder is None)
    if folder is None:
        write_json(target,result)
    elif read_json(target)!=result:
        raise ValueError("Different distribution of visits")
    return result
