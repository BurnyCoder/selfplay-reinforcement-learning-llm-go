"""Recompute the acceptance rule, including failed attempts, before deployment or display."""
from statistics import median

from . import az_greedy
from .partition_check import FILE, choose_mode, result
from .registry import DESIGN, digest

__all__ = ["FILE","describe","validated","write"]


def validated(record):
    """No new model or hidden change of input may inherit these measurements."""
    if record.get("failure") or record["input"]!=digest(az_greedy.FILE):
        raise ValueError("Invalid source or incomplete timing record")
    trials = record["trials"]
    if any(t["decision"]!=result(t) for t in trials.values()) or record["mode"]!=choose_mode(trials):
        raise ValueError("Decoder decision is inconsistent with paired measurements")
    return record["mode"]


def describe(raw):
    """Distinguish the effect of padding from an exact active-width measurement."""
    chosen = validated(raw)
    modes = {}
    for key,item in raw["trials"].items():
        times,checks = [],[]
        for row,shrink in zip(item["rows"],reversed(item["shrinking"]),strict=True):
            timings = [1000*median(row[name])/row["tokens"] for name in ("eager","replay")]
            checks.extend(row["comparisons"]+[shrink])
            times.append([row["width"],*timings,row["exact"],shrink["exact"]])
        modes[key] = {**item["decision"],"times":times,"comparisons":sum(x["features"] for x in checks),
                      "differences":sum(x["different_features"] for x in checks),
                      "cache":sum(x["unequal_cache_tensors"] for x in checks),
                      "maximum":max(x["max_abs"] for x in checks)}
    summary = []
    for key,m in modes.items():
        name = "Padded" if key=="shared" else "Exact-width"
        verdict = "accepted" if key==chosen else "rejected"
        speed = "" if m["speedup"] is None else f" Step-time ratio {m['speedup']:.2f}×."
        summary.append(f"{name} decoder {verdict}. {m['differences']:,} of {m['comparisons']:,} hidden features "
                       f"differed, with {m['cache']:,} unequal cache tensors across checks.{speed}")
    summary.append("Repeated teacher-forced steps only. Game time includes generation, search and other work.")
    return {"id":"partition-check","summary":" ".join(summary),"modes":modes,"mode":chosen,
            **{k:raw[k] for k in ("revision","completed","resources")}}


def write(x,folder):
    """Keep the per-width outcomes and distinguish changing-batch checks from timing comparisons."""
    from .reports import resources, save

    links = ("[Protocol and references](../../reviews/38-graph-boundaries.md) · "
             f"[Timing and equality checks](../../../results/checks/{FILE.name}) · "
             f"[Source](https://github.com/{DESIGN['github']}/blob/{x['revision']}/src/go_study/partition_check.py)")
    notes = ("We compared the same saved prompt continuations with the prior piecewise decoder. "
             "Each time is the median of three paired totals over two prompt sets, divided by steps. "
             "The ratio sums medians before dividing. Separate checks against ordinary Transformers "
             "removed one row and reversed the others at every step. Exact means the hidden states "
             "and all checked cache tensors were identical. Counts include repeats and these extra checks. "
             "Timings omit graph creation, prompt processing, sampling, logs, optimization and Go search.")
    caveat = ("Batch shape can change floating-point rounding. Keep the original weights, legal mask, "
              "sampling, complete responses and move-selection procedure intact. Benchmarks cannot cover "
              "every new position, answer length or future set of weights. Check the first step of each "
              "new graph at runtime and keep the ordinary reference if it disagrees.")
    body = ["# Decoder projections during natural-length generation",links,x["summary"],notes]
    for key,m in x["modes"].items():
        name = "Padded projections" if key=="shared" else "Projections at the actual width"
        body.extend([f"## {name}",f"Maximum absolute hidden difference {m['maximum']:.7g}.",
                     "\n".join(["| Rows | Prior ms | Candidate ms | Exact in timing check | Exact after reordering |",
                                "|---:|---:|---:|:---:|:---:|",
                                *(f"| {n} | {a:.3f} | {b:.3f} | {same} | {change} |"
                                  for n,a,b,same,change in m["times"])])])
    save(folder/"experiment.md","\n\n".join([*body,caveat,resources(x)]))
    save(folder/"learnings.md","\n\n".join(["# Effects of batch shape",x["summary"],caveat,links]))
