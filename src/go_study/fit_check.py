"""Audit the prospective fixed-batch test. No network or GPU is needed for verification.

See reports/reviews/07-fixed-batch.md for the decision, sample rule and scope.
Model outputs are logits for every action and one signed scalar per position.
"""
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, xlogy

from .audit import LOSSES, compare, examples
from .records import read_json
from .registry import LOCAL, RESULTS

STEPS = 128
KL_LIMIT = 0.10
VALUE_LIMIT = 0.25
RESULT = RESULTS/"checks"/"fixed-batch.json"


def balanced(source):
    """Take the first distinct eligible prompt per side and reward in the recorded permutation."""
    chosen, seen = {}, set()
    for r in source:
        key = (int(r["id"].rsplit("/",1)[1]) % 2, r["outcome"])
        if key in chosen or not key[1] or sum(r["legal"])<2 or r["prompt"] in seen:
            continue
        chosen[key] = {**r,"legal":np.asarray(r["legal"]).tolist(),
                       "target":np.asarray(r["target"]).tolist()}
        seen.add(r["prompt"])
        if len(chosen)==4:
            break
    if set(chosen)!={(color,z) for color in (0,1) for z in (-1,1)}:
        raise ValueError("Incomplete fixed-batch sample")
    return list(chosen.values())


def assess(rows, prediction):
    """Score each example separately, allowing genuine soft targets and masked logits.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.xlogy.html
    """
    t = np.asarray([r["target"] for r in rows],dtype=float)
    legal = np.asarray([r["legal"] for r in rows],dtype=bool)
    z = np.asarray([r["outcome"] for r in rows],dtype=float)
    logits = np.asarray(prediction["logits"],dtype=float)
    values = np.asarray(prediction["values"],dtype=float)
    if (t.ndim!=2 or t.shape!=legal.shape or t.shape!=logits.shape or values.shape!=z.shape
            or not np.isfinite(logits).all() or not np.isfinite(values).all() or (np.abs(values)>1).any()
            or np.any(t<0) or np.any(t[~legal]!=0) or not np.allclose(t.sum(1),1,atol=1e-8,rtol=0)):
        raise ValueError("Invalid prediction, policy target or legal mask")
    logp = log_softmax(np.where(legal,logits,-np.inf),axis=1)
    # Avoid 0*(-inf) on illegal moves. xlogy handles the continuous limit at zero.
    ce = -(t*np.where(legal,logp,0.)).sum(1)
    entropy = -xlogy(t,t).sum(1)
    kl = ce-entropy
    error = np.abs(z-values)
    return {"policy":float(ce.mean()),"target_entropy":float(entropy.mean()),
            "kl":float(kl.mean()),"position_kl":kl.tolist(),"max_kl":float(kl.max()),
            "value_mse":float(np.mean(error**2)),"max_value_error":float(error.max()),
            "value_error":error.tolist(),"action":logp.argmax(1).tolist()}


def summarize(rows, trace, final):
    """The endpoint is fixed. An unusually good intermediate prediction cannot substitute for it."""
    if len(trace)!=STEPS or rows!=balanced(rows):
        raise ValueError("Unexpected fixed-batch size, order or class balance")
    maximum = dict.fromkeys(LOSSES,0.)
    prompts = {"prompts":[r["prompt"] for r in rows], "examples":[r["id"] for r in rows]}
    for i,entry in enumerate(trace,1):
        if entry["step"]!=i:
            raise ValueError("Missing or repeated optimizer step")
        errors = compare({**prompts,**entry},rows,entry["metrics"])
        maximum = {k:max(maximum[k],v) for k,v in errors.items()}
    uniform = {"logits":np.zeros_like(trace[0]["logits"]),"values":np.zeros(len(rows))}
    first = trace[0]["metrics"]
    gradients = all(np.isfinite(first[k]) and first[k]>0 for k in ("policy_grad","value_grad"))
    endpoint = assess(rows,final)
    passed = gradients and endpoint["max_kl"]<=KL_LIMIT and endpoint["max_value_error"]<=VALUE_LIMIT
    return {"pass":bool(passed),"head_gradients":bool(gradients),"updates":STEPS,
            "kl_limit":KL_LIMIT,"value_limit":VALUE_LIMIT,"maximum_loss_error":maximum,
            "reference":assess(rows,trace[0]),"uniform":assess(rows,uniform),"final":endpoint}


def check(d):
    """Recompute all metrics and compare the last predictions to a fresh reload."""
    for k in ("values","logits"):
        a,b = (np.asarray(d[name][k]) for name in ("final","reload"))
        if a.shape!=b.shape or not np.allclose(a,b,rtol=1e-5,atol=1e-5):
            raise ValueError("Fixed-batch checkpoint failed the reload test")
    # Permit round-off differences across CPU libraries. A decision and move choice must match exactly.
    expected = summarize(d["rows"],d["trace"],d["final"])

    def same(a,b):
        if isinstance(a,dict):
            return isinstance(b,dict) and set(a)==set(b) and all(same(v,b[k]) for k,v in a.items())
        if isinstance(a,(bool,int)):
            return type(a) is type(b) and a==b
        return np.shape(a)==np.shape(b) and np.allclose(a,b,atol=1e-12,rtol=1e-12)

    if not same(expected,d["summary"]):
        raise ValueError("Fixed-batch summary differs from recorded predictions")


def verify(folder=None):
    """Derive prompts and targets from the released games, then recompute every logged loss."""
    d = read_json(RESULT)
    run = d["source_run"]
    frozen = read_json(RESULTS/"runs"/f"{run}.json")
    job = frozen["config"]["job"]
    block = frozen["training"]["blocks"][0]
    if (job["band"]!=0 or job["run_id"]!=run or job["start"]!="post" or job["arm"]!="A"
            or job["search"]!="puct" or job["block_one"]!="pure" or not frozen.get("evaluation")
            or frozen["reload"]["exports"]["start"]!=d["start_sha256"]
            or block["raw_sha256"]!=d["raw_sha256"] or block["selection_sha256"]!=d["selection_sha256"]):
        raise ValueError("The fixed-batch check must use the evaluated post-trained pilot initialization")
    fresh = balanced(examples(Path(folder) if folder else LOCAL/run,1,block))
    if fresh!=d["rows"]:
        raise ValueError("Could not reproduce the fixed-batch result")
    check(d)
    return d["summary"]
