"""Verify the frozen pilot prefix before comparing repeated actor predictions.

PyTorch warns that batch reductions can differ numerically. These comparisons
measure the observed discrepancy. They cannot identify a particular kernel.
https://github.com/pytorch/pytorch/blob/main/docs/source/notes/numerical_accuracy.md
"""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import batched
from statistics import median

import numpy as np

from .records import read_json, read_lines, write_json, write_lines
from .registry import LOCAL, LOGS, RESULTS, digest
from .rollout import new_games, play_batch
from .value_check import PILOT, completed

# The first public prefix predates inspection of repeated outputs. This is a post hoc check.
PREFIX = 4
TRACE = "actor-batches.jsonl.zst"
SUMMARY = RESULTS/"checks"/"pilot-batches.json"


def extract(folder,limit):
    """Keep only board inputs, numeric predictions and gaps between adjacent prediction records."""
    block,previous = 1,None
    for file in sorted(folder.glob("*.jsonl.zst")):
        for row in read_lines(file):
            event = row["event"]
            if event=="prediction":
                if row["role"]!="actor":
                    raise ValueError("Unexpected predictor")
                stamp = datetime.fromisoformat(row["at"])
                gap = None if previous is None else round((stamp-previous).total_seconds()*1000)
                yield {k:row[k] for k in ("prompts","logits","values")}|{"gap_ms":gap}
                previous = stamp
                continue
            previous = None
            if event=="block":
                if block==limit:
                    return
                block += 1
    raise ValueError("Incomplete actor sequence")


class Audit:
    """One frozen actor. Never compare across an optimizer step or reuse a legal mask."""

    def __init__(self,frames):
        self.frames = frames
        self.first,self.sizes,self.groups = {},{},{}
        self.counts = Counter()
        self.gaps = defaultdict(list)

    def emit(self,*args,**kwargs):
        """Suppress duplicate live logs while replaying an already recorded move."""

    def compare(self,state,prompt,n,out):
        """Compare every occurrence with the first in the block, and separately by batch size."""
        c = self.counts
        key = prompt,n
        if key in self.sizes:
            c["same_size"] += 1
            c["same_changed"] += int(not np.array_equal(self.sizes[key],out))
        else:
            self.sizes[key] = out
        if prompt not in self.first:
            self.first[prompt] = out
            return
        c["repeat"] += 1
        ref = self.first[prompt]
        if np.array_equal(ref,out):
            return
        c["changed"] += 1
        diff = abs(ref-out)
        c["logit_max"] = max(c["logit_max"],float(diff[:-1].max()))
        c["value_max"] = max(c["value_max"],float(diff[-1]))
        # Positional superko depends on history. Compare both vectors on THIS node's mask.
        a,b = ref[:-1][state.legal],out[:-1][state.legal]
        first,later = a==a.max(),b==b.max()
        c["top_changed"] += int(not np.array_equal(first,later))
        c["disjoint"] += int(not (first & later).any())

    def predict(self,states):
        """Reconstruct inputs from full histories before trusting any logged score."""
        row = next(self.frames,None)
        if row is None:
            raise ValueError("Actor batch missing")
        prompts = tuple(s.prompt for s in states)
        n = len(prompts)
        if set(row)!={"prompts","logits","values","gap_ms"} or list(prompts)!=row["prompts"]:
            raise ValueError("Unexpected actor trace or prompt")
        logits,values = np.asarray(row["logits"]),np.asarray(row["values"])
        if (logits.shape!=(n,states[0].pass_move+1) or values.shape!=(n,)
                or logits.dtype.kind!="f" or values.dtype.kind!="f"
                or not np.isfinite(logits).all() or not (np.abs(values)<=1).all()):
            raise ValueError("Invalid actor outputs")
        if (gap:=row["gap_ms"]) is not None:
            if type(gap) is not int or gap<0:
                raise ValueError("Invalid prediction interval")
            self.gaps[n].append(gap)
        self.counts.update(calls=1,inputs=n)
        output = np.column_stack((logits,values))
        if prompts in self.groups:
            self.counts["whole_repeats"] += int(np.array_equal(output,self.groups[prompts]))
        else:
            self.groups[prompts] = output
        for state,prompt,pair in zip(states,prompts,output,strict=True):
            self.compare(state,prompt,n,pair)
        return logits,values


def replay_block(spec,block,games,audit):
    """Rebuild self-play trees, seeds, decisions and complete games with recorded responses."""
    for group in batched(games,spec.parallel):
        copy = new_games(spec,block,group[0]["index"])
        play_batch(copy,spec,block,audit.predict,audit,lambda _:None)
        if copy!=list(group):
            raise ValueError("Actor replay differs from saved games")


def measure(folder):
    """Check all archived input and response rows, then summarize their numerical differences."""
    from .training import Spec

    data = completed(folder)
    spec = Spec(**(data["config"]|{"job":PILOT}))
    trace = folder/TRACE
    frames = iter(read_lines(trace))
    blocks,gaps = [],defaultdict(list)
    for row in data["training"]["blocks"][:PREFIX]:
        block = row["block"]
        path = folder/f"blocks/{block:02d}.jsonl.zst"
        if digest(path)!=row["raw_sha256"]:
            raise ValueError("Unverified raw games")
        audit = Audit(frames)
        replay_block(spec,block,read_lines(path),audit)
        if audit.counts["inputs"]!=row["evaluations"]:
            raise ValueError("Network input count mismatch")
        blocks.append(dict(audit.counts,block=block,sha256=row["raw_sha256"]))
        for n,sample in audit.gaps.items():
            gaps[n].extend(sample)
    if len(blocks)!=PREFIX or next(frames,None) is not None:
        raise ValueError("Missing or extra actor batches")
    timing = [{"n":n,"count":len(v),"median_ms":median(v)} for n,v in sorted(gaps.items())]
    return {"run_id":PILOT.run_id,"sha256":digest(trace),"blocks":blocks,"timing":timing}


def check(d,values):
    """Tie the trace to the independently verified outcome sample and reject impossible totals."""
    if (d["run_id"]!=PILOT.run_id or values["run_id"]!=d["run_id"] or len(d["blocks"])!=PREFIX
            or len(values["blocks"])<PREFIX):
        raise ValueError("Wrong pilot prefix")
    for i,(b,v) in enumerate(zip(d["blocks"],values["blocks"][:PREFIX],strict=True),1):
        row = Counter(b)
        if (b["block"]!=v["block"] or b["block"]!=i or b["sha256"]!=v["sha256"]
                or not 0<=row["disjoint"]<=row["top_changed"]<=row["changed"]<=row["repeat"]<row["inputs"]
                or not 0<=row["same_changed"]<=row["same_size"]<=row["repeat"]
                or not 0<=row["whole_repeats"]<row["calls"]<=row["inputs"]):
            raise ValueError("Inconsistent actor batch totals")


def run(folder=None):
    """Only the producer can extract a trace. A supplied folder is always read-only."""
    base = folder or LOCAL/PILOT.run_id
    if folder is None and not SUMMARY.exists():
        write_lines(base/TRACE,extract(LOGS/PILOT.run_id,PREFIX))
    result = measure(base)
    if folder is None and not SUMMARY.exists():
        write_json(SUMMARY,result)
    elif read_json(SUMMARY)!=result:
        raise ValueError("Batch replay differs from published evidence")
    return result
