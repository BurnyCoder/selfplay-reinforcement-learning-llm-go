"""A pre-study engineering check on the released timing model. No moves are scored.

Run after board selection. Do not select a model by speed, change the registered
number of positions, or expose any test opening to the benchmark.
"""
import math
import time
from statistics import median

import numpy as np
import torch

from .go import State
from .records import Journal, now, read_json, write_json
from .registry import LOCAL, RESULTS, digest, stable_seed
from .search import choose

BATCHES = (16,8,4,1)
RUNTIME = RESULTS/"runtime.json"


def decision(data):
    """Fixed engineering criterion. An unsupported graph leaves the original eager player intact."""
    if data.get("failure"):
        return {"enable":False,"speedup":None}
    rows = data["measurements"]
    if tuple(x["batch"] for x in rows)!=BATCHES or any(
        len(x[k])!=3 or not all(v>0 and math.isfinite(v) for v in x[k])
        for x in rows for k in ("eager","graph")
    ):
        raise ValueError("Incomplete paired timing measurements")
    eager,graph = (sum(median(row[k]) for row in rows) for k in ("eager","graph"))
    ratio = eager/graph
    passed = (data["initial_and_final_equal"] and data["search_equal"]
              and data["reserved_extra_mib"]<=1024 and ratio>=1.10)
    return {"enable":bool(passed),"speedup":ratio}


def probes(size,version):
    """Disjoint deterministic nonterminal boards from a development-only random stream."""
    rng = np.random.default_rng(stable_seed("graph-probes",size,version))
    result = []
    for i in range(max(BATCHES)):
        s = State(size)
        for _ in range(12+i+version):
            s = s.play(int(rng.choice(np.flatnonzero(s.legal[:-1]))))
        result.append(s)
    return result


def selection(spec):
    """Never enable this path for calibration, unverified configurations or changed boards."""
    if (not spec.job.pilot or not spec.volume or spec.job.arm!="A" or spec.job.start!="post"
            or not RUNTIME.is_file()):
        return False
    data = read_json(RUNTIME)
    if data["size"]!=spec.size or data["decision"]!=decision(data):
        raise ValueError("Changed runtime decision")
    return data["decision"]["enable"]


def timed_call(player,states,graphs):
    """Include prompt encoding, host transfers and full journal writes in both measurements."""
    player.graphs = graphs
    torch.cuda.synchronize()
    start = time.monotonic()
    values = player.predict(states)
    torch.cuda.synchronize()
    return values,time.monotonic()-start


def identical(old,new):
    """Compare every exported logit, visit and value with exact shape and equality."""
    if any(not np.array_equal(a,b) for a,b in zip(old,new,strict=True)):
        raise ValueError("Prediction or tree difference in graph replay")


def measure(player,spec,space,result):
    """Exercise all graph batch sizes both before and after a checkpoint replacement."""
    states = probes(spec.size,0)
    # First action is a full standard search from the already trained timing experiment.
    seeds = [stable_seed("verify-graph",i) for i in range(len(states))]
    choose(states,player.predict,seeds,"puct",trials=spec.trials)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    initial = torch.cuda.memory_reserved()
    graphs = player.new_graphs(max(BATCHES))
    for endpoint,name in enumerate(("start","final")):
        player.graphs = graphs
        player.reload(space.weights(name))
        states = probes(spec.size,endpoint)
        for n in range(max(BATCHES),0,-1):
            eager,_ = timed_call(player,states[:n],None)
            cached,_ = timed_call(player,states[:n],graphs)
            identical(eager,cached)
        if set(graphs.cache)!=set(range(1,max(BATCHES)+1)):
            raise ValueError("Could not check every batch size")
    result["initial_and_final_equal"] = True
    pairs = []
    for mode in (None,graphs):
        player.graphs = mode
        choices = choose(states,player.predict,seeds,"puct",trials=spec.trials)
        pairs.append([(x.move,x.probabilities,x.value,x.visits,x.q,x.target,x.evaluations) for x in choices])
    for old,new in zip(*pairs,strict=True):
        identical(old,new)
    result["search_equal"] = True
    for i,n in enumerate(BATCHES):
        times = {"batch":n,"eager":[],"graph":[]}
        for rep in range(3):
            order = [("eager",None),("graph",graphs)]
            if (i+rep)%2:
                order.reverse()
            outputs = []
            for label,mode in order:
                output,seconds = timed_call(player,states[:n],mode)
                times[label].append(seconds)
                outputs.append(output)
            identical(*outputs)
        result["measurements"].append(times)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    result["reserved_extra_mib"] = max(0,torch.cuda.memory_reserved()-initial)/2**20


def benchmark(run):
    """Use only the released timing export. Errors remain in the journal and disable replay."""
    from .model import Player
    from .phases import load_spec, require_release
    from .training import Workspace

    spec = load_spec(LOCAL/run)
    if not spec.job.pilot or spec.job.run_id!=run or spec.volume or RUNTIME.exists():
        raise ValueError("Expected the selected timing model without an existing benchmark")
    receipt = require_release("trained-"+run)
    space = Workspace.for_job(spec.job)
    choice = read_json(space.raw/"calibration.json")["choice"]
    if not choice or choice[0]!=spec.size:
        raise ValueError("Board choice incomplete")
    saved = read_json(space.raw/"reload.json")["exports"]
    if any(digest(space.weights(key))!=sha for key,sha in saved.items()):
        raise ValueError("Published export mismatch")
    result = {"record":"timing","run_id":run,"size":spec.size,"revision":receipt["github"],
              "at":now(),"initial_and_final_equal":False,"search_equal":False,"measurements":[]}
    with Journal("benchmark-"+run) as log:
        player = Player(spec.job,spec.size,log)
        try:
            measure(player,spec,space,result)
        except (RuntimeError,ValueError) as exc:
            log.emit("unsupported",message=str(exc))
            result["failure"] = type(exc).__name__
        result["decision"] = decision(result)
        result["resources"] = log.meter.sample()
        result["finished_at"] = now()
        write_json(RUNTIME,result)
        log.emit("complete",decision=result["decision"])
