"""Block-one teacher interventions. No engine call is reachable from a pure training block."""
import time
from itertools import batched

import numpy as np

from .go import State
from .records import read_json, read_lines, write_json, write_lines
from .registry import DATA, DESIGN, digest, jobs, stable_seed
from .rollout import finish, samples, select_games
from .training import Workspace

VISITS = DESIGN["search"]["teacher_visits"]
DIVERSE_PLIES = 10


def parent(job):
    """Match the exact unassisted sibling by checkpoint, interface and ordered seed."""
    ref = next(x for x in jobs() if x.run_id==job.parent_games)
    if ((ref.start,ref.seed,ref.output,ref.update) != (job.start,job.seed,job.output,job.update)
            or ref.block_one!="pure" or ref.arm not in ("A","B")):
        raise ValueError("Invalid first-block source")
    return Workspace.for_job(ref)


class Instructor:
    """Cache completed teacher queries separately so long jobs resume without changing labels."""

    def __init__(self, engine, root=DATA/"teacher", locate=parent):
        if engine.role != "teacher":
            raise ValueError("Evaluation networks cannot teach")
        self.engine, self.root, self.locate = engine, root, locate
        self.on_batch = lambda: None

    def provide(self, spec, space):
        """Only intervention block one can read the cache. Four imitation variants share a seed."""
        kind = spec.job.block_one
        if kind not in ("relabel","imitate"):
            raise ValueError("Pure jobs must not use a teacher")
        name = spec.job.parent_games if kind=="relabel" else f"shared-{spec.job.seed}"
        folder = self.root / ("development" if spec.job.pilot else "study") / name
        identity = {"kind":kind,"size":spec.size,"volume":spec.volume,"seed":spec.job.seed,
                    "visits":VISITS,"early":DIVERSE_PLIES,"engine":self.engine.identity}
        check = folder/"source.json"
        if check.exists() and read_json(check) != identity:
            raise ValueError("Wrong teacher data source")
        write_json(check,identity)
        self.calls = 0
        t = time.monotonic()
        if kind == "relabel":
            games,ids = self.relabel(spec,space,folder)
        else:
            games,ids = self.imitate(spec,folder)
        write_json(space.raw/"teacher.json",{**identity, "name":name, "seconds":time.monotonic()-t,
                                            "calls_this_process":self.calls,
                                            "effective_queries":len(ids) if kind=="relabel" else
                                            sum(len(g["moves"]) for g in games)})
        return games,ids

    def cached(self,folder,key,states,seeds):
        """Recover whole query batches by full history and assigned streams, never by board alone."""
        path = folder/f"{key}.jsonl.zst"
        signatures = [{"history":list(s.moves),"seed":k} for s,k in zip(states,seeds,strict=True)]
        if path.exists():
            saved = list(read_lines(path))
            if [r["input"] for r in saved] != signatures:
                raise ValueError("Teacher prefix mismatch")
            return [r["output"] for r in saved]
        outputs = self.engine.batch(states,VISITS,seeds)
        write_lines(path,({"input":s,"output":o} for s,o in zip(signatures,outputs,strict=True)))
        self.calls += len(states)
        self.on_batch()
        return outputs

    def relabel(self,spec,space,folder):
        """Copy the unassisted selection verbatim. Keep observed actions, policy traces and outcomes."""
        reference = self.locate(spec.job)
        if digest(reference.weights("start")) != digest(space.weights("start")):
            raise ValueError("Initialization differs from paired run")
        source = read_json(reference.raw/"training.json")["blocks"][0]
        if (source["source"]!="pure" or source["raw_sha256"]!=digest(reference.games(1))
                or source["selection_sha256"]!=digest(reference.selected(1))):
            raise ValueError("Unverified parent")
        games = list(read_lines(reference.games(1)))
        ids = read_json(reference.selected(1))
        samples(games,ids,"pure")
        wanted, positions = set(ids), {}
        for g in games:
            g["source"] = "relabel"
            s = State(spec.size)
            for i,move in enumerate(g["moves"]):
                key = f"{g['id']}/{i}"
                if key in wanted:
                    positions[key] = (s,g["decisions"][i])
                s = s.play(move)
        for i,batch in enumerate(batched(ids,spec.parallel)):
            states = [positions[k][0] for k in batch]
            seeds = [stable_seed(spec.job.seed,"relabel",k) for k in batch]
            replies = self.cached(folder,f"labels-{i:06d}",states,seeds)
            for key,reply in zip(batch,replies,strict=True):
                d = positions[key][1]
                d.update(source="relabel",parent_target=d["target"],target=reply["target"],teacher=reply)
        return games,ids

    def imitate(self,spec,folder):
        """Draw early actions from edge fractions, then take order zero. Imitate the actual action."""
        seed = spec.job.seed
        games = []
        while sum(len(g["moves"]) for g in games) < spec.volume:
            first = len(games)
            batch = [{"id":f"teacher/{seed}/{i}","index":i,"moves":[],"decisions":[],
                      "source":"imitate","search":"katago","size":spec.size,"actor_block":None}
                     for i in range(first,first+spec.parallel)]
            states = [State(spec.size) for _ in batch]
            ply = 0
            while active := [i for i,s in enumerate(states) if not s.done]:
                prompts = [states[i] for i in active]
                seeds = [stable_seed(seed,"imitate",first+i,ply) for i in active]
                replies = self.cached(folder,f"play-{first:06d}-{ply:06d}",prompts,seeds)
                for i,key,reply in zip(active,seeds,replies,strict=True):
                    g,s = batch[i],states[i]
                    m = (int(np.random.default_rng(key).choice(len(s.legal),p=reply["target"]))
                         if ply<DIVERSE_PLIES else reply["move"])
                    target = [0.]*len(s.legal)
                    target[m] = 1.
                    g["decisions"].append({"source":"imitate","legal":np.flatnonzero(s.legal).tolist(),
                                           "teacher":reply,"target":target})
                    g["moves"].append(m)
                    states[i] = s.play(m)
                    if states[i].done:
                        finish(g,states[i])
                ply += 1
            games.extend(batch)
        return games,select_games(games,spec.volume,seed,1)
