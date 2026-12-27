"""Prospective paired check of decoder partitions. No targets, new answers or match games."""
from copy import deepcopy
from functools import partial

import torch

from . import az_greedy
from .decode_check import ALL_WIDTHS, benchmark, compare, decide, inputs, prompts
from .decode_partition import Partition
from .decode_replay import Decoder
from .decode_report import checked
from .records import Journal, now, write_json
from .registry import LOCAL, LOGS, RESULTS, digest

FILE = RESULTS/"checks"/"language-decode-partition.json"


def result(trial):
    """Apply the original exactness and timing rule plus a genuine changing-width check."""
    rows = trial["rows"]
    if tuple(x["width"] for x in rows)!=ALL_WIDTHS:
        raise ValueError("Incomplete width comparison")
    decision = decide(rows,ALL_WIDTHS)
    checked({"rows":rows,"decision":decision,"design":"all-widths","input":digest(az_greedy.FILE)})
    changes = trial["shrinking"]
    if tuple(x["width"] for x in changes)!=ALL_WIDTHS[::-1]:
        raise ValueError("Incomplete changing-width check")
    for x in changes:
        ok = not (x["different_features"] or x["max_abs"] or x["unequal_cache_tensors"])
        if x["exact"]!=ok or x["features"]!=x["width"]*1024:
            raise ValueError("Wrong number of comparison features or wrong agreement")
        decision["enable"] &= ok
    return decision


def choose_mode(trials):
    """Only try the exact-size fallback after a failed shared-capacity trial."""
    passed = result(trials["shared"])["enable"]
    if set(trials)!=({"shared"} if passed else {"shared","exact"}):
        raise ValueError("Unexpected fallback decision")
    if passed:
        return "shared"
    return "exact" if result(trials["exact"])["enable"] else None


def shrinking(player,log,mode):
    """Check all rows through repeated removals and reversals against direct Transformers."""
    model = player.text
    data = prompts(player.codec,max(ALL_WIDTHS),0)
    log.emit("teacher_forcing",mode=mode,width=max(ALL_WIDTHS),**data)
    a,steps = inputs(model,data)
    b = deepcopy(a)
    indices = torch.arange(len(data["tokens"]),device=steps[0][0].device)
    decoder,checks = None,[]
    for width,tensors in zip(reversed(ALL_WIDTHS),steps[:len(ALL_WIDTHS)],strict=True):
        x,mask,pos = (t.index_select(0,indices) for t in tensors)
        if decoder is None or mode=="exact":
            decoder = Partition(model,b,x,capacity=width if mode=="exact" else max(ALL_WIDTHS))
        else:
            decoder.reset(b)
        ref = model(input_ids=x,attention_mask=mask,position_ids=pos,cache=a,use_cache=True)
        a = ref.cache
        h = decoder.step(x,mask,pos,b)
        check = compare({"eager":(0,ref.last_hidden_state,a),"replay":(0,h,b)})
        checks.append({"width":width,**check})
        log.emit("shrink",mode=mode,indices=indices.tolist(),**checks[-1])
        if width>1:
            keep = torch.arange(width-1,0,-1,device=x.device)
            a.reorder_cache(keep)
            b.reorder_cache(keep)
            indices = indices.index_select(0,keep)
    return checks


def trial(player,log,mode,record):
    """Report all widths, including unfavorable measurements, in the same fixed order."""
    current = {"rows":[]}
    record["trials"][mode] = current
    log.emit("benchmark",method=mode)
    for width in ALL_WIDTHS:
        capacity = max(ALL_WIDTHS) if mode=="shared" else width
        factory = partial(Partition,capacity=capacity)
        current["rows"].append(benchmark(player,width,log,candidate=factory,reference=Decoder))
        torch.cuda.empty_cache()
    current["shrinking"] = shrinking(player,log,mode)
    current["decision"] = result(current)
    return current["decision"]["enable"]


def main():
    """Benchmark after publication, separate from live self-play, with the original archive."""
    from .az_model import LanguagePlayer, specification
    from .phases import require_release

    source = require_release()
    output = LOCAL/"partition"/(source["github"]+".json")
    if output.exists():
        raise ValueError("Already measured this revision")
    with Journal("partition-check",root=LOGS/"engineering") as log:
        r = {"revision":source["github"],"input":digest(az_greedy.FILE),"started":now(),
             "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"trials":{},
             "timing_keys":{"eager":"existing piecewise decoder","replay":"proposed partition"}}
        try:
            player = LanguagePlayer(specification(),log)
            with torch.inference_mode():
                if not trial(player,log,"shared",r):
                    trial(player,log,"exact",r)
            r["mode"] = choose_mode(r["trials"])
        except (RuntimeError,ValueError,TypeError,AttributeError,IndexError) as error:
            r["failure"] = type(error).__name__+": "+str(error)
            raise
        finally:
            r.update(completed=now(),resources=log.meter.sample())
            write_json(output,r)
            log.emit("partition_check",**r)


if __name__=="__main__":
    main()
