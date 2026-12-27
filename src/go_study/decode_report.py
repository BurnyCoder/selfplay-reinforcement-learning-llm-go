"""Check raw paired measurements before displaying them or enabling one-token acceleration."""
from statistics import median

from . import az_greedy
from .decode_check import ALL_WIDTHS, EXPANDED, FILE, STEPS, WIDTHS, decide
from .registry import DESIGN, digest

__all__ = ["EXPANDED", "FILE", "LINK", "checked", "describe", "write"]

LINK = "https://github.com/"+DESIGN["github"]+"/blob/main/reports/experiments/decode-check/experiment.md"


def checked(r):
    """Derive times and equality from each comparison, with no exception for slow batches."""
    if r.get("failure") or r["input"]!=digest(az_greedy.FILE):
        raise ValueError("Unexpected decoder test source")
    for item in r["rows"]:
        pairs = item["comparisons"]
        if len(pairs)!=6:
            raise ValueError("Expected three passes on two independent inputs")
        for key in ("eager","replay"):
            if item[key]!=[a[key]+b[key] for a,b in zip(pairs[:3],pairs[3:],strict=True)]:
                raise ValueError("Timing totals disagree")
        for c in pairs:
            exact = not c["different_features"] and not c["unequal_cache_tensors"] and not c["max_abs"]
            if c["exact"]!=exact or c["features"]!=item["width"]*STEPS*1024:
                raise ValueError("Hidden or cached tensors disagree")
        if (item["exact"]!=all(p["exact"] for p in pairs)
                or item["max_abs"]!=max(p["max_abs"] for p in pairs)):
            raise ValueError("Inconsistent numerical measurements")
    widths = ALL_WIDTHS if r.get("design")=="all-widths" else WIDTHS
    result = decide(r["rows"],widths)
    if r["decision"]!=result:
        raise ValueError("Changed activation criterion")
    return widths if result["enable"] else ()


def describe(r):
    """Prompt counts and teacher-forced repeats are not independent strength observations."""
    selected = checked(r)
    isolated = r.get("design")=="all-widths"
    condition = "without concurrent self-play" if isolated else "with a concurrent self-play job"
    count = sum(x["features"] for row in r["rows"] for x in row["comparisons"])
    times = [[row["width"],*[1000*median(row[k])/row["tokens"] for k in ("eager","replay")]]
             for row in r["rows"]]
    return {"summary":(f"Piecewise decoder replay on {r['gpu']}. "
                       f"{count:,} hidden feature comparisons including repeats. "
                       f"{'All matched, including cache states.' if selected else 'Acceleration disabled.'} "
                       f"The ratio of summed median step times was {r['decision']['speedup']:.2f}× "
                       f"{condition}. This excludes prompt prefill, capture, sampling, "
                       "logging, training and search. It cannot predict end-to-end speed."),
            "id":"decode-check-compact" if isolated else "decode-check","widths":list(selected),"times":times,"resources":r["resources"],
            "completed":r["completed"],"revision":r["revision"]}


def write(x,folder):
    """Publish this as a runtime experiment, separate from Go performance."""
    from .reports import resources, save

    table = ["| Simultaneous rows | Ordinary ms per step | Replay ms per step |",
             "|---:|---:|---:|",*(f"| {b} | {e:.2f} | {r:.2f} |" for b,e,r in x["times"])]
    isolated = x["id"]=="decode-check-compact"
    source = EXPANDED if isolated else FILE
    links = ("[Design and references](../../reviews/35-decode-acceleration.md) · "
             f"[All measurements](../../../results/checks/{source.name}) · "
             f"[Source](https://github.com/{DESIGN['github']}/blob/{x['revision']}/src/go_study/decode_check.py)")
    note = ("Full attention still runs in PyTorch on the growing sequence. We replay fixed-shape "
            "linear-attention layers between these attention operations. We compared the final hidden vectors at "
            "each step and the final dynamic keys, values, convolution and recurrent states. Both methods received "
            "the same saved inputs. No answer was generated or shortened by this timing check.")
    caveat = ("Device memory was shared with the long sampled answers of the active game. "
              "The difference between widths may reflect memory pressure. Future checks should run alone. "
              "This affects timing, not the recorded equality. Equality on this finite sample cannot rule out "
              "a discrepancy on new inputs or weights. A fresh implementation needs its own test.")
    if isolated:
        caveat = ("No other study process used the GPU. Each width is compared with its own ordinary execution. "
                  "Changing batch membership can change floating-point results even when replay agrees within "
                  "each shape. The probes do not cover every generated sequence or optimizer state.")
    save(folder/"experiment.md","\n\n".join(["# Unbounded decoder timing",links,x["summary"],"\n".join(table),
                                            note,caveat,resources(x)]))
    save(folder/"learnings.md","\n\n".join(["# What the decoder check measures",x["summary"],caveat,links]))
