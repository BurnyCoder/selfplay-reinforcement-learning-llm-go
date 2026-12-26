"""Replay actual opening searches, then remove the value term at the second selection only.

The replay uses the same fixed actor responses. It cannot evaluate an unobserved
child of a counterfactual action. The intervention therefore stops at selection.
See reports/reviews/05-search-diagnostics.md.
"""
import json
import math
from collections import Counter
from itertools import batched

import numpy as np
import zstandard as zstd

from .go import State
from .records import read_lines, write_lines
from .registry import LOGS, digest, stable_seed
from .root_visits import CFG, DEPTH, root_prior
from .search import choose, tied_max

FILENAME = "opening-search.jsonl.zst"


def compare_batch(states,seeds,frames,actual,trials):
    """Check all factual calls and tree statistics before interpreting the local intervention."""
    def rerun(budget):
        index = 0

        def predict(batch):
            nonlocal index
            if index>=len(frames):
                raise ValueError("Missing predicted leaves")
            frame = frames[index]
            index += 1
            if frame["prompts"]!=[s.prompt for s in batch]:
                raise ValueError("Different opening prompt")
            return np.asarray(frame["logits"]),np.asarray(frame["values"])

        decisions = choose(states,predict,seeds,"puct",train=True,trials=budget)
        if budget==trials and index!=len(frames):
            raise ValueError("Unexpected extra call")
        return decisions

    stats = Counter(batches=len(frames))
    full = rerun(trials)
    for result,(move,d) in zip(full,actual,strict=True):
        vectors = ((result.probabilities,"policy"),(result.target,"target"),(result.q,"q"))
        if (result.move!=move or result.evaluations!=d["evaluations"] or result.value!=d["value"]
                or not np.array_equal(result.visits,d["visits"])
                or any(not np.allclose(v,d[k],atol=1e-12,rtol=0) for v,k in vectors)):
            raise ValueError("Replayed decision differs from the saved game")
    for seed,(_,d),one,two in zip(seeds,actual,rerun(1),rerun(2),strict=True):
        if len(d["legal"])<=1:
            continue
        legal,prior,rng = root_prior(d,seed)
        i = tied_max((CFG["pb_init"]+math.log1p(2/CFG["pb_base"]))*prior,rng)
        if legal[i]!=one.move:
            raise ValueError("First edge mismatch")
        # Mctx parent-and-sibling scaling. Only the first visited edge has a nonzero candidate bonus.
        # https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L53-L84
        gap = (one.q[one.move]-one.value)/2
        scale = max(gap,0)/max(abs(gap),1e-8)
        explore = math.sqrt(2)*(CFG["pb_init"]+math.log1p(3/CFG["pb_base"]))*prior
        explore[i] /= 2
        factual = explore.copy()
        factual[i] += scale
        saved = rng.bit_generator.state
        second = legal[tied_max(factual,rng)]
        if second!=int((two.visits-one.visits).argmax()):
            raise ValueError("Second edge mismatch")
        rng.bit_generator.state = saved
        without_value = legal[tied_max(explore,rng)]
        stats.update(decisions=1,repeat=int(second==one.move),neutral=int(without_value==one.move),
                     changed=int(second==one.move and without_value!=one.move),
                     reverse=int(second!=one.move and without_value==one.move),
                     positive_gap=int(gap>0),value_sum=float(one.value),top_sum=float(prior.max()))
    return dict(stats)


def extract_batches(log,parallel):
    """Keep only prediction packets preceding a requested ply. Later retries supersede older ones."""
    records,pending = {},[]
    for file in sorted(log.glob("*.jsonl.zst")):
        with zstd.open(file,"rt",encoding="utf-8") as stream:
            for line in stream:
                head = line[:112]
                if '"event":"prediction"' in head:
                    pending.append(line)
                    continue
                if '"event":"move"' in head:
                    item = json.loads(line)
                    if item["ply"]<=DEPTH:
                        index = int(item["game"].rsplit("/g",1)[1])
                        key = item["block"],index//parallel,item["ply"]-1
                        records[key] = pending
                pending = []
    for (block,group,ply),lines in sorted(records.items()):
        predictions = (json.loads(row) for row in lines)
        # No journal paths, exception text, hardware samples or unrelated model calls enter the archive.
        frames = [{k:row[k] for k in ("prompts","logits","values")} for row in predictions
                  if row.get("role","actor")=="actor"]
        yield {"block":block,"group":group,"ply":ply,"frames":frames}


def replay(folder,record,summary,extract):
    """Process each actual parallel batch in game order, including short games and passes."""
    cfg = record["config"]
    job = cfg["job"]
    path = folder/FILENAME
    if extract:
        write_lines(path,extract_batches(LOGS/job["run_id"],cfg["parallel"]))
    batches = iter(read_lines(path))
    results = []
    for row in summary["blocks"]:
        b = row["block"]
        counts = Counter()
        minimum = cfg["size"]**2+1
        games = read_lines(folder/"blocks"/f"{b:02d}.jsonl.zst")
        for group,subset in enumerate(batched(games,cfg["parallel"])):
            boards = [State(cfg["size"]) for _ in subset]
            for ply in range(DEPTH):
                active = [(s,g) for s,g in zip(boards,subset,strict=True) if not s.done]
                if not active:
                    break
                batch = next(batches,None)
                if not batch or (batch["block"],batch["group"],batch["ply"])!=(b,group,ply):
                    raise ValueError("Opening batch missing or reordered")
                seeds = [stable_seed(job["seed"],job["start"],"self-play",b,g["index"],ply) for _,g in active]
                actual = [(g["moves"][ply],g["decisions"][ply]) for _,g in active]
                minimum = min(minimum,*(len(d["legal"]) for _,d in actual))
                counts.update(compare_batch([s for s,_ in active],seeds,batch["frames"],actual,cfg["trials"]))
                boards = [s if s.done else s.play(g["moves"][ply]) for s,g in zip(boards,subset,strict=True)]
        if counts["decisions"]!=row["opening"]["choices"]:
            raise ValueError("Different opening sample")
        results.append({"block":b, "minimum_legal":minimum, **counts})
    if next(batches,None) is not None:
        raise ValueError("Extra opening records")
    return {"sha256":digest(path),"blocks":results}
