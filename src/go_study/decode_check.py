"""Numerical and timing check on archived self-play, without generating moves or updating weights."""
import math
import time
from copy import deepcopy
from statistics import median

import torch

from . import az_greedy
from .decode_replay import Decoder, state_tensors
from .records import Journal, now, read_json, write_json
from .registry import LOCAL, LOGS, RESULTS, digest

WIDTHS = (1,4,8,16)
ALL_WIDTHS = tuple(range(1,17))
EXPANDED = RESULTS/"checks"/"language-decode-compact.json"
STEPS = 24
FILE = RESULTS/"checks"/"language-decode.json"


def decide(rows,widths=WIDTHS):
    """Never relax equivalence or cherry-pick widths based on timing observations."""
    fail = {"enable":False,"speedup":None}
    if widths not in (WIDTHS,ALL_WIDTHS) or tuple(r["width"] for r in rows)!=widths:
        return fail
    for r in rows:
        if (not r["exact"] or r["max_abs"]!=0 or r["samples"]!=2 or r["tokens"]!=2*STEPS
                or any(len(r[k])!=3 or not all(math.isfinite(x) and x>0 for x in r[k]) for k in ("eager","replay"))):
            return fail
    eager = [median(r["eager"]) for r in rows]
    replay = [median(r["replay"]) for r in rows]
    ratio = sum(eager)/sum(replay)
    return {"enable":ratio>=1.10 and all(a>b for a,b in zip(eager,replay,strict=True)),"speedup":ratio}


def prompts(codec,width,offset):
    """Use only previously recorded non-test prompts. Two offsets change both text and cache state."""
    raw = read_json(az_greedy.FILE)
    pairs = [(r["prompts"],r["tokens"]) for r in raw["completed"]]
    pairs.extend(zip(raw["reason_prompts"]["prompts"],raw["explaining"]["tokens"],strict=True))
    chosen = [pairs[(i+offset)%len(pairs)] for i in range(width)]
    encoded = [codec.ids(q)+answer[:offset] for q,answer in chosen]
    n = max(map(len,encoded))
    return {"prompts":[q for q,_ in chosen],"offset":offset,
            "prefill":[[codec.tok.pad_token_id]*(n-len(ids))+ids for ids in encoded],
            "mask":[[0]*(n-len(ids))+[1]*len(ids) for ids in encoded],
            "tokens":[a[offset:offset+STEPS] for _,a in chosen]}


def inputs(model,data):
    """Prefill once. Use identical input tensors for ordinary and replayed one-token steps."""
    def tensor(x):
        return torch.tensor(x,device=model.embed_tokens.weight.device)
    mask = tensor(data["mask"])
    pos = (mask.cumsum(-1)-1).clamp_min(0)
    prefix = model(input_ids=tensor(data["prefill"]),attention_mask=mask,
                   position_ids=pos,use_cache=True).cache
    steps = []
    pos = pos[:,-1:]
    for token in tensor(data["tokens"]).T:
        mask = torch.cat((mask,torch.ones_like(pos)),1)
        pos = pos+1
        steps.append((token[:,None].contiguous(),mask,pos))
    return prefix,steps


def measure(model,cache,steps,decoder):
    """Time only the original or piecewise forward, after preparing all teacher-forced inputs."""
    cache = deepcopy(cache)
    if decoder:
        decoder.reset(cache)
    states = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for x,mask,pos in steps:
        if decoder:
            h = decoder.step(x,mask,pos,cache)
        else:
            h = model(input_ids=x,attention_mask=mask,position_ids=pos,cache=cache,use_cache=True).last_hidden_state
        states.append(h)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return elapsed,torch.stack(states),cache


def compare(pair):
    """Compare every hidden feature, terminal recurrent state and all growing key/value tensors."""
    ea,baseline,a = pair["eager"]
    er,trial,b = pair["replay"]
    if trial.shape!=baseline.shape or trial.dtype!=baseline.dtype:
        raise ValueError("Unexpected decoder shape or dtype")
    different = int((trial!=baseline).sum())
    largest = (trial.float()-baseline.float()).abs().max().item()
    if not math.isfinite(largest):
        raise FloatingPointError("Nonfinite decoder output")

    def tensors(c):
        yield from state_tensors(c)
        for layer in c.layers:
            if not hasattr(layer,"conv_states"):
                yield layer.keys
                yield layer.values
    unequal = sum(not torch.equal(l,r) for l,r in zip(tensors(a),tensors(b),strict=True))
    return {"eager":ea,"replay":er,"different_features":different,"features":trial.numel(),
            "unequal_cache_tensors":unequal,"max_abs":largest,"exact":not different and not unequal}


def benchmark(actor,width,log,*,candidate=Decoder,reference=None):
    """Repeated paired timings with alternating order and a second independent prefill."""
    player,decoder = actor.text,None
    row = {"width":width,"eager":[0.]*3,"replay":[0.]*3,"comparisons":[],"tokens":0,"samples":0}
    for offset in (0,7):
        sample = prompts(actor.codec,width,offset)
        log.emit("teacher_forcing",width=width,**sample)
        prefix,steps = inputs(player,sample)
        if decoder is None:
            baseline = reference(player,deepcopy(prefix),steps[0][0]) if reference else None
            torch.cuda.synchronize()
            start = time.perf_counter()
            decoder = candidate(player,deepcopy(prefix),steps[0][0])
            torch.cuda.synchronize()
            row["capture_seconds"] = time.perf_counter()-start
        row["tokens"] += len(steps)
        row["samples"] += 1
        for i in range(3):
            order = ("eager","replay") if (offset+i)%2==0 else ("replay","eager")
            pair = {}
            for key in order:
                pair[key] = measure(player,prefix,steps,decoder if key=="replay" else baseline)
                row[key][i] += pair[key][0]
            check = compare(pair)
            log.emit("comparison",width=width,offset=offset,order=order,**check)
            row["comparisons"].append(check)
            del pair
    row["exact"] = all(c["exact"] for c in row["comparisons"])
    row["max_abs"] = max(c["max_abs"] for c in row["comparisons"])
    return row


def main():
    """Run after a public release. Keep all times, failures and raw comparison counts."""
    from .az_model import LanguagePlayer, specification
    from .phases import require_release

    source = require_release()
    output = LOCAL/"language-decode"/(source["github"]+".json")
    if output.exists():
        raise ValueError("This revision was already measured")
    with Journal("decode-check",root=LOGS/"engineering") as log:
        result = {"revision":source["github"],"input":digest(az_greedy.FILE),"started":now(),
                  "design":"all-widths","torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"rows":[]}
        try:
            player = LanguagePlayer(specification(),log)
            with torch.inference_mode():
                for width in ALL_WIDTHS:
                    result["rows"].append(benchmark(player,width,log))
                    torch.cuda.empty_cache()
        except (ValueError,RuntimeError,TypeError,AttributeError,IndexError) as error:
            result["failure"] = type(error).__name__+": "+str(error)
            raise
        finally:
            result.update(decision=decide(result["rows"],ALL_WIDTHS),completed=now(),resources=log.meter.sample())
            write_json(output,result)
            log.emit("decoder_check",**result)


if __name__=="__main__":
    main()
