"""Prospective GPU test for conserving real prompt histories through batch changes.

Use archived continuations only. Rows are discarded or introduced to exercise the
cache, never scored as games and never offered to the learner.
"""
import math
import time
from copy import deepcopy
from statistics import median

import torch

from . import az_greedy
from .decode_bank import Bank
from .decode_check import ALL_WIDTHS, compare, inputs, prompts
from .decode_join import combine
from .decode_partition import Partition
from .records import Journal, now, write_json
from .registry import LOCAL, LOGS, RESULTS, digest

INITIAL = RESULTS/"checks"/"language-decode-flow.json"
RETEST = RESULTS/"checks"/"language-decode-flow-retest.json"
FILE = RETEST if RETEST.is_file() else INITIAL
WIDTHS = ALL_WIDTHS[::-1]+ALL_WIDTHS
OFFSETS = (0,7,0)


def decide(checks):
    """Report each pass including first-use creation. A single disagreement disqualifies reuse."""
    if tuple(x["width"] for x in checks)!=WIDTHS*len(OFFSETS):
        raise ValueError("Missing or reordered active widths")
    for i,x in enumerate(checks):
        ok = not (x["different_features"] or x["unequal_cache_tensors"] or x["max_abs"])
        if (x["features"]!=x["width"]*1024 or x["exact"]!=ok
                or x["incoming"]!=(i%len(WIDTHS)>=len(ALL_WIDTHS))
                or not all(0<x[k] and math.isfinite(x[k]) for k in ("prior","bank"))):
            raise ValueError("Invalid accuracy, time or schedule")
    def time_per_pass(k):
        return median(sum(x[k] for x in checks[i:i+len(WIDTHS)]) for i in range(0,len(checks),len(WIDTHS)))
    ratio = time_per_pass("prior")/time_per_pass("bank")
    return {"enable":all(x["exact"] for x in checks) and ratio>=1.10,"ratio":ratio}


def describe(raw):
    """Aggregate without converting this isolated timing check into a training forecast."""
    if raw.get("failure") or digest(az_greedy.FILE)!=raw["input"] or decide(raw["rows"])!=raw["decision"]:
        raise ValueError("Incomplete or inconsistent decoder test")
    rows = raw["rows"]
    matched = sum(x["exact"] for x in rows)
    status = "accepted" if raw["decision"]["enable"] else "rejected"
    retry = "retest_of" in raw
    if retry and raw["retest_of"]!=digest(INITIAL):
        raise ValueError("Wrong link to prior measured implementation")
    features = sum(t["different_features"] for t in rows)
    tensors = sum(t["unequal_cache_tensors"] for t in rows)
    return {"id":"flow-check-retest" if retry else "flow-check","summary":(
        f"Reusing exact-size graphs was {status}. {matched}/{len(rows)} changing batches matched throughout. "
        f"{features:,} hidden features and {tensors:,} cached tensors differed across checks. "
        f"The ratio of rebuilding to reuse time was {raw['decision']['ratio']:.2f}× "
        "in the median pass with one step per width. The test stresses capture cost and does not measure game speed."),
        "times":[[sum(x[k] for x in rows[i:i+len(WIDTHS)]) for k in ("prior","bank")]
                 for i in range(0,len(rows),len(WIDTHS))],
        **{k:raw[k] for k in ("decision","resources","completed","revision")}}


def select(prefix,indices):
    """Independently copy every branch of the original prefill before it is reused."""
    c = deepcopy(prefix)
    c.reorder_cache(indices)
    return c


def reference_append(cache,mask,extra,other):
    """A row-wise oracle. Build each valid suffix separately instead of padding whole tensors."""
    lengths = [int(x) for x in [*mask.sum(1),*other.sum(1)]]
    maximum = max(lengths)
    valid = torch.zeros((len(lengths),maximum),device=mask.device,dtype=mask.dtype)
    for i,n in enumerate(lengths):
        valid[i,-n:] = 1
    for a,b in zip(cache.layers,extra.layers,strict=True):
        if hasattr(a,"conv_states"):
            a.cumulative_length_linear.fill_(maximum)
            for key in ("conv_states","recurrent_states"):
                old,new = getattr(a,key),getattr(b,key)
                for k,buf in old.items():
                    old[k] = torch.stack([*buf,*new[k]])
        else:
            for field in ("keys","values"):
                x,y = getattr(a,field),getattr(b,field)
                out = x.new_zeros((len(lengths),x.shape[1],maximum,x.shape[-1]))
                for i,(row,n) in enumerate(zip([*x,*y],lengths,strict=True)):
                    out[i,:,-n:] = row[:,-n:]
                setattr(a,field,out)
    return cache,valid


def timed(model,bank,x,mask,positions,cache):
    """Include allocation or rebinding and one step. Synchronize before and after the timing."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    decoder = bank(model,cache,x) if bank else Partition(model,cache,x,capacity=len(x))
    hidden = decoder.step(x,mask,positions,cache)
    torch.cuda.synchronize()
    return time.perf_counter()-start,hidden,cache


def walk(player,bank,log,offset,rep,checks):
    """Shrink and reverse survivors. Then start fresh and grow with unequal-length histories."""
    model = player.text
    data = prompts(player.codec,max(ALL_WIDTHS),offset)
    log.emit("teacher_forcing",**data)
    prefix,steps = inputs(model,data)
    device = steps[0][0].device
    tokens = torch.tensor(data["tokens"],device=device)
    start_mask = torch.tensor(data["mask"],device=device)
    for incoming in (False,True):
        for i,width in enumerate(ALL_WIDTHS if incoming else ALL_WIDTHS[::-1]):
            if i==0:
                rows = torch.arange(width,device=device)
                a,b = select(prefix,rows),select(prefix,rows)
                mask = start_mask[rows]
            elif incoming:
                idx = torch.tensor([i],device=device)
                a,expected = reference_append(a,mask,select(prefix,idx),start_mask[idx])
                b,mask = combine(b,mask,select(prefix,idx),start_mask[idx])
                if not torch.equal(mask,expected):
                    raise ValueError("Physical positions differ from the row-wise oracle")
                rows = torch.cat((rows,idx))
            else:
                ids = torch.arange(width,0,-1,device=device)
                for cache in (a,b):
                    cache.reorder_cache(ids)
                rows,mask = rows[ids],mask[ids]
            x = tokens[rows,i-rows if incoming else i][:,None]
            pos = mask.sum(1,keepdim=True)
            mask = torch.cat((mask,torch.ones_like(pos)),1)
            # Check ordinary execution as well as the old exact-width capture on the same shape.
            ref = model(input_ids=x,attention_mask=mask,position_ids=pos,cache=deepcopy(a),use_cache=True)
            pair = {}
            for key in (("eager","replay") if (rep+i)%2==0 else ("replay","eager")):
                pair[key] = timed(model,None if key=="eager" else bank,x,mask,pos,a if key=="eager" else b)
            row = compare(pair)
            old = compare({"eager":(0,ref.last_hidden_state,ref.cache),"replay":pair["eager"]})
            if not old["exact"]:
                raise ValueError("Prior kernel differs from ordinary Transformers")
            row["prior"],row["bank"] = row.pop("eager"),row.pop("replay")
            row.update(width=width,incoming=incoming,rep=rep)
            checks.append(row)
            log.emit("transition",**row)
            del pair,ref


def main():
    """Require the public protocol and write all partial evidence even if the device fills up."""
    from .az_model import LanguagePlayer, specification
    from .phases import require_release

    source = require_release()
    output = LOCAL/"flow-check"/(source["github"]+".json")
    if output.exists():
        raise ValueError("Already measured this revision")
    with Journal("flow-check",root=LOGS/"engineering") as log:
        r = {"revision":source["github"],"input":digest(az_greedy.FILE),"started":now(),
             "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"rows":[]}
        if INITIAL.exists():
            r["retest_of"] = digest(INITIAL)
        try:
            player = LanguagePlayer(specification(),log)
            with torch.inference_mode():
                prefill,_ = inputs(player.text,prompts(player.codec,1,0))
                bank = Bank(player.text,prefill,max(ALL_WIDTHS))
                for i,offset in enumerate(OFFSETS):
                    walk(player,bank,log,offset,i,r["rows"])
                r["decision"] = decide(r["rows"])
        except (RuntimeError,ValueError,TypeError,AttributeError,IndexError) as error:
            r["failure"] = type(error).__name__+": "+str(error)
            raise
        finally:
            r.update(completed=now(),resources=log.meter.sample())
            write_json(output,r)
            log.emit("flow-check",**r)


if __name__=="__main__":
    main()

def write(x,folder):
    """Report each pass and explain the deliberately high frequency of changes."""
    from .registry import DESIGN
    from .reports import resources, save

    source = INITIAL if x["id"]=="flow-check" else RETEST
    links = ("[Design and review](../../reviews/39-continuous-search.md) · "
             f"[Complete comparison](../../../results/checks/{source.name}) · "
             f"[Source](https://github.com/{DESIGN['github']}/blob/{x['revision']}/src/go_study/flow_check.py)")
    table = "\n".join(["| Pass | Previous seconds | Reuse seconds |","|---:|---:|---:|",
                       *(f"| {i} | {a:.4f} | {b:.4f} |" for i,(a,b) in enumerate(x["times"],1))])
    lesson = ("We compared with ordinary Transformers and with the preceding exact-width implementation. "
              "Both reordering and admitting new rows were tested. These artificial batches change size "
              "at almost every decoder step. Real generation includes multiple steps at the same width, "
              "prefill, sampling, cache movement, logging, readouts and search. We do not extrapolate "
              "from this ratio. New batching can change floating-point rounding even if the implementation "
              "matches on the same batch. This check is independent of Go strength.")
    save(folder/"experiment.md","\n\n".join(["# Interleaving independent Qwen requests",links,x["summary"],table,
                                             lesson,resources(x)]))
    save(folder/"learnings.md","\n\n".join(["# Decoder scheduling",x["summary"],lesson,links]))
