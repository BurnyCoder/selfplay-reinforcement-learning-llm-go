"""One isolated development check on the initial post-trained player.

The only source of supervision is the completed pilot's first block. The ordinary
training and evaluation workers cannot select these example IDs or load this export.
"""
import gc
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch

from .audit import compare, examples
from .fit_check import RESULT, STEPS, balanced, summarize
from .phases import pilot_spec, require_release
from .records import Journal, Paused, Snapshots, now, pause_requested, read_json, write_json
from .registry import DATA, RESULTS, ROOT, digest, stable_seed
from .study_lock import TOLERANCE, software
from .training import Workspace


def learn(player, rows, log, saves):
    """Reuse the actual optimizer and loss, including clipping. Pause only between updates."""
    opt = player.optimizer()
    saved = saves.restore()
    trace = []
    if saved is not None:
        player.restore(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        trace = saved["trace"]
        log.emit("resumed",updates=len(trace),phase="fit")
    for step in range(len(trace)+1,STEPS+1):
        previous = log.live.get("train_batch")
        metrics = {k:float(v) for k,v in player.update(rows,opt,len(rows)).items()}
        batch = log.live["train_batch"]
        if previous is batch:
            raise ValueError("Did not observe predictions for this update")
        compare(batch,rows,metrics)
        trace.append({"step":step,"logits":batch["logits"],"values":batch["values"],"metrics":metrics})
        log.emit("update",step=step,examples=step*len(rows),**metrics)
        pause = pause_requested(log)
        if pause or step%32==0 or step==STEPS:
            saves.save({"model":player.weights(),"optimizer":opt.state_dict(),"trace":trace,
                        "cpu_rng":torch.get_rng_state(),
                        "cuda_rng":torch.cuda.get_rng_state() if torch.cuda.is_available() else None})
            log.emit("checkpoint",updates=step,phase="fit")
        if pause:
            raise Paused("fit")
    return trace


def predict(player, rows):
    """Use exactly the audited prompts, without exposing outcome, target or legal mask to Qwen."""
    logits,values = player.predict([SimpleNamespace(prompt=r["prompt"]) for r in rows])
    return {"logits":logits.tolist(),"values":values.tolist()}


def train():
    """Restore the start checkpoint only after the pilot evaluation is public and reviewed."""
    from .model import Player

    if RESULT.exists():
        raise RuntimeError("The fixed-batch result is already recorded")
    spec = pilot_spec("main")
    job = spec.job
    run = job.run_id
    source = RESULTS/"runs"/f"{run}.json"
    if not source.exists() or not read_json(source).get("evaluation"):
        raise RuntimeError("The post-trained pilot must be evaluated first")
    if not (ROOT/"reports"/"reviews"/f"{run}.md").is_file():
        raise RuntimeError("Review the pilot before running this check")
    revision = require_release("evaluated-"+run)["github"]
    frozen = read_json(source)
    space = Workspace.for_job(job)
    initial = space.weights("start")
    if (frozen["config"]!=asdict(spec) or frozen["reload"]["exports"]["start"]!=digest(initial)
            or not job.pilot or job.start!="post" or job.arm!="A" or job.search!="puct"):
        raise ValueError("Unexpected fixed-batch source")
    block = frozen["training"]["blocks"][0]
    rows = balanced(examples(space.raw,1,block))
    name = run.replace("dev-pilot-","dev-fit-")
    settings = {"job":{**asdict(job),"run_id":name},"size":spec.size,
                "updates":STEPS,"batch":len(rows),"source":run}
    identity = str(stable_seed("fit-v1",settings,rows,digest(initial)))
    saves = Snapshots(DATA/"runs"/name/"recovery",identity)
    export = space.weights("fixed")
    with Journal(name) as log:
        log.emit("starting",phase="fit",settings=settings,revision=revision)
        player = Player(job,spec.size,log)
        player.reload(initial)
        trace = learn(player,rows,log,saves)
        final = predict(player,rows)
        player.export(export)
        log.emit("complete",updates=len(trace),examples=len(rows)*len(trace))
        del player
        gc.collect()
        torch.cuda.empty_cache()
        reloaded = Player(job,spec.size,log)
        reloaded.reload(export)
        fresh = predict(reloaded,rows)
        for key in ("logits","values"):
            np.testing.assert_allclose(fresh[key],final[key],**TOLERANCE)
        summary = summarize(rows,trace,final)
        result = {"source_run":run,"id":name,"size":spec.size,"revision":revision,
                  "at":now(),"software":software(),"resources":log.meter.sample(),
                  "start_sha256":digest(initial),"fixed_sha256":digest(export),
                  "raw_sha256":block["raw_sha256"],"selection_sha256":block["selection_sha256"],
                  "rows":rows,"trace":trace,"final":final,"reload":fresh,"summary":summary}
        write_json(RESULT,result)
        log.emit("verified",stage="fit",summary=summary)
        return summary
