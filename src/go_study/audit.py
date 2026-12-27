"""Independent checks for self-play supervision and parameter changes.

This module never calls a network. The public trace contains only reconstructed
training examples and their predictions. See docs/audit.md for the two equations.
"""
import json
import math
from collections import defaultdict
from itertools import batched

import numpy as np
import zstandard as zstd
from scipy.special import log_softmax

from .go import State
from .records import read_json, read_lines, write_lines
from .registry import DESIGN, LOGS, digest, stable_seed

BATCH = DESIGN["training"]["batch"]
FIELDS = ("examples","prompts","logits","values")
LOSSES = ("policy","value_mse","loss")


def trace(folder,steps):
    """Match each update to its microbatches, discarding only attempts rolled back on resume.

    Keeping serialized lines by step avoids retaining millions of Python floats.
    Rotating a log segment can split a single step across several files.
    """
    saved, pending = {}, []
    for path in sorted(folder.glob("*.jsonl.zst")):
        # TextIOWrapper supplies line iteration, which ZstdDecompressionReader alone lacks.
        # https://docs.python.org/3/library/io.html#io.TextIOWrapper
        with zstd.open(path,"rt",encoding="utf-8") as stream:
            for line in stream:
                # The event precedes the payload in records.Journal. Skip the much larger MCTS traffic.
                head = line[:112]
                if '"event":"train_batch"' in head:
                    pending.append(line)
                elif '"event":"starting"' in head:
                    pending = []
                elif '"event":"resumed"' in head:
                    step = json.loads(line)["updates"]
                    saved = {k:v for k,v in saved.items() if k<=step}
                    pending = []
                elif '"event":"update"' in head:
                    step = json.loads(line)["step"]
                    if not pending or step in saved:
                        raise ValueError(f"Ambiguous optimizer step {step}")
                    saved[step],pending = pending,[]
    if set(saved)!=set(range(1,steps+1)):
        raise ValueError("Missing or unexpected completed updates in journal")
    for step in range(1,steps+1):
        parts = [json.loads(line) for line in saved.pop(step)]
        fields = FIELDS + (("digits","digit_tokens","digit_logits") if "digits" in parts[0] else ())
        yield {"step":step,**{k:[x for part in parts for x in part[k]] for k in fields}}


def compare(observed,rows,expected):
    """Compute AlphaZero's two data terms from independent float64 arrays.

    https://arxiv.org/pdf/1712.01815#page=3 and
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
    """
    if (observed["examples"]!=[x["id"] for x in rows] or
            observed["prompts"]!=[x["prompt"] for x in rows]):
        raise ValueError("Unexpected game, ply or prompt used in training")
    logits = np.asarray(observed["logits"],dtype=np.float64)
    values = np.asarray(observed["values"],dtype=np.float64)
    target = np.asarray([r["target"] for r in rows],dtype=np.float64)
    legal = np.asarray([r["legal"] for r in rows],dtype=bool)
    outcome = np.asarray([r["outcome"] for r in rows])
    if (logits.shape!=target.shape or values.shape!=outcome.shape or not np.isfinite(logits).all()
            or not np.isfinite(values).all() or (np.abs(values)>1).any()):
        raise ValueError("Invalid training predictions")
    logp = log_softmax(np.where(legal,logits,-np.inf),axis=1)
    policy = float(-(target[legal]*logp[legal]).sum()/len(rows))
    value = float(np.mean((values-outcome)**2))
    actual = (policy,value,policy+value)
    errors = {}
    for key,v in zip(LOSSES,actual,strict=True):
        if not math.isclose(v,expected[key],abs_tol=3e-5,rel_tol=2e-6):
            raise ValueError(f"Cannot reconstruct {key} from the replay")
        errors[key] = abs(v-expected[key])
    return errors


def examples(folder,b,summary):
    """Rebuild the signed reward by ply parity and derive the PUCT target from integer counts."""
    base = folder/"blocks"/f"{b:02d}"
    games,selected = base.with_suffix(".jsonl.zst"),base.with_suffix(".selection.json")
    if digest(games)!=summary["raw_sha256"] or digest(selected)!=summary["selection_sha256"]:
        raise ValueError("Changed source for the loss audit")
    order = read_json(selected)
    required = set(order)
    found = {}
    config = read_json(folder/"config.json") if (folder/"config.json").exists() else None
    language = config and config.get("job",{}).get("search")=="alphazero"
    replay = read_lines(games)
    if language:
        from .az_replay import draw, pool
        from .verbal import TERMINAL_RUN

        replay = pool(folder,b)
        run = config["job"].get("run_id")
        if draw(replay,len(order),config["job"]["seed"],b,run)!=order:
            raise ValueError("Wrong sample from the replay buffer")
    for g in replay:
        state = State(g["size"])
        for ply,(action,d) in enumerate(zip(g["moves"],g["decisions"],strict=True)):
            key = f"{g['id']}/{ply}"
            if d["source"]=="pure" and g["search"]=="gumbel":
                from .gumbel_audit import verify

                # Verify unselected roots too. This check is shared by the public CPU replay.
                config = config or read_json(folder/"config.json")
                job = config["job"]
                seed = stable_seed(job["seed"],job["start"],"self-play",b,g["index"],ply)
                if job["search"]!="gumbel" or d["legal"]!=np.flatnonzero(state.legal).tolist():
                    raise ValueError("Different Gumbel actor or legal moves")
                verify(action,d,config["trials"],seed)
            if key in required:
                target = np.asarray(d["target"],dtype=np.float64)
                if d["source"]=="pure" and g["search"] in ("puct","alphazero"):
                    visits = np.asarray(d["visits"])
                    target = visits/visits.sum()
                    if language and run==TERMINAL_RUN:
                        from .az_terminal import audit_policy

                        target = audit_policy(state,d["visits"])
                outcome = (-1 if ply%2 else 1)*g["winner"]
                prompt = state.prompt
                if g["search"]=="alphazero":
                    prompt = {k:d["text"][k] for k in ("prompt","tokens")}
                found[key] = {"id":key,"prompt":prompt,"legal":state.legal,"target":target,
                              "outcome":outcome}
            state = state.play(action)
        if not state.done or state.winner!=g["winner"]:
            raise ValueError("Wrong result during independent loss reconstruction")
    if ((len(order)!=len(required) and not language) or set(found)!=required
            or len(order)!=summary["examples"]):
        raise ValueError("Invalid training subset")
    return [found[key] for key in order]


def verify_updates(folder,train):
    """Recalculate every loss from the public trajectories, selections and per-example outputs."""
    path = folder/"updates.jsonl.zst"
    updates = iter(read_lines(path))
    from .verbal import DIGIT_RUN

    if train.get("run_id")==DIGIT_RUN:
        from .az_numbers import DigitCodec
        from .az_run import check_readout

        codec = DigitCodec()
    else:
        codec = None
    maximum = dict.fromkeys(LOSSES,0.)
    step = count = 0
    for b,block in enumerate(train["blocks"],1):
        for rows in batched(examples(folder,b,block),BATCH):
            entry = next(updates,None)
            metrics = train["metrics"][step]
            step += 1
            count += len(rows)
            if (not entry or len(rows)!=BATCH or entry["step"]!=step or metrics["step"]!=step
                    or metrics["block"]!=b or metrics["examples"]!=count):
                raise ValueError(f"Wrong update sequence at {step}")
            if codec is not None:
                check_readout(codec,entry)
            for name,error in compare(entry,rows,metrics).items():
                maximum[name] = max(maximum[name],error)
    if step!=train["updates"] or count!=train["examples"] or next(updates,None) is not None:
        raise ValueError("Update count mismatch")
    return {"steps":step,"examples":count,"maximum_error":maximum,"sha256":digest(path)}


def delta(start,end,wanted,scale):
    """Measure changed trainable entries, plus actual low-rank weight differences.

    LoRA Eq. 3, https://arxiv.org/pdf/2106.09685v2#page=4 . Safetensors uses
    memory maps. Slice large embeddings so the CPU audit needs no GPU memory.
    """
    from safetensors import safe_open

    result = defaultdict(lambda:{"changed":0,"parameters":0,"l2":0.})
    adapters = {"modules":0,"changed":0,"l2":0.}
    with safe_open(start,framework="pt") as old, safe_open(end,framework="pt") as new:
        if set(old.keys())!=set(new.keys()) or not set(wanted).issubset(old.keys()):
            raise ValueError("Inconsistent exported parameter sets")
        for key in sorted(old.keys()):
            x,y = old.get_tensor(key),new.get_tensor(key)
            if x.shape!=y.shape or x.dtype!=y.dtype or wanted.get(key,x.numel())!=x.numel():
                raise ValueError(f"Inconsistent tensor {key}")
            group = key.split(".")[0]
            for a,b in zip(x.view(-1).split(1_048_576),y.view(-1).split(1_048_576),strict=True):
                changes = int((a!=b).sum())
                if key not in wanted:
                    if changes:
                        raise ValueError(f"Frozen tensor changed in export {key}")
                    continue
                total = result[group]
                total["changed"] += changes
                total["parameters"] += a.numel()
                total["l2"] += float((a.double()-b.double()).square().sum())
            if ".lora_A." in key:
                other = key.replace(".lora_A.",".lora_B.")
                before = old.get_tensor(other).double() @ x.double()
                after = new.get_tensor(other).double() @ y.double()
                norm2 = float((after-before).square().sum())*scale**2
                adapters["modules"] += 1
                adapters["changed"] += int(norm2>0)
                adapters["l2"] += norm2
    if adapters["modules"]:
        result["adapters"] = adapters
    for item in result.values():
        item["l2"] = math.sqrt(item["l2"])
        if not math.isfinite(item["l2"]):
            raise ValueError("Nonfinite parameter difference")
    return dict(result)


def audit(space,record):
    """Build the public evidence once and verify it again at each subsequent release."""
    train = record["training"]
    path = space.raw/"updates.jsonl.zst"
    if not path.exists():
        write_lines(path,trace(LOGS/train["run_id"],train["updates"]))
    verified = verify_updates(space.raw,train)
    cfg = record["model"]["training"]
    changes = {name:delta(space.weights("start"),space.weights(name),record["model"]["trainable"],
                          cfg["alpha"]/cfg["rank"])
               for name in record["reload"]["exports"] if name!="start"}
    return {"replay":verified,"changes":changes}
