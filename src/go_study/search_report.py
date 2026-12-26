"""Descriptive within-game comparisons. No seed-level inference or checkpoint selection here.

See reports/reviews/05-search-diagnostics.md for the question and elementary bounds
on the difference between a point mass and the observed root visit distribution.
"""
import math

from .root_visits import DEPTH


def check(record,d):
    """Match the frozen blocks before using a compact summary in any public output."""
    cfg = record["config"]
    trials = cfg["trials"]
    source = [b for b in record["training"]["blocks"] if b["source"]=="pure"]
    if (cfg["job"]["search"]!="puct" or d["run_id"]!=cfg["job"]["run_id"] or d["trials"]!=trials
            or d["opening_plies"]!=DEPTH or not source or len(source)!=len(d["blocks"])):
        raise ValueError("Wrong search run, coverage or budget")
    for x,b in zip(d["blocks"],source,strict=True):
        a = x["all"]
        forced = a["roots"]-a["choices"]
        if (x["block"]!=b["block"] or b["raw_sha256"]!=x["sha256"]
                or a["roots"]!=b["positions"] or x["selected"]["roots"]!=b["examples"]
                or not b["games"]<=x["opening"]["roots"]<=b["games"]*DEPTH
                or a["terminal"]!=(trials+1)*a["roots"]-b["evaluations"]
                or not math.isclose((a["visited"]+forced)/a["roots"],b["mean_visited"],abs_tol=1e-10)):
            raise ValueError("Root counts differ from the frozen games")
        for group in ("all","opening","selected"):
            r = x[group]
            n = r["choices"]
            changed = n-r["same_target"]
            # Each changed target has at least one traversal on a different legal action.
            if (not 0<=n<=r["roots"] or not 0<=r["different_action"]<=changed<=n
                    or not changed<=trials*r["mass_elsewhere"]<=changed*(trials-1)
                    or not n+changed<=r["visited"]<=min(r["legal"],n+changed*(trials-1))
                    or not 2*n<=r["legal"]<=(cfg["size"]**2+1)*n
                    or not 0<=r["terminal"]<=r["roots"]*trials
                    or any(v>a[k] for k,v in r.items())):
                raise ValueError("Inconsistent visit subset")
    if "early" in d:
        for x,e in zip(d["blocks"],d["early"]["blocks"],strict=True):
            n = e["decisions"]
            if (e["block"]!=x["block"] or n!=x["opening"]["choices"] or not n
                    or not 0<=e["changed"]<=e["repeat"]<=n or not 0<=e["reverse"]<=e["neutral"]<=n
                    or e["repeat"]-e["neutral"]!=e["changed"]-e["reverse"]
                    or not e["changed"]<=e["positive_gap"]<=n or e["batches"]<=0
                    or not 1<=e["minimum_legal"]<=cfg["size"]**2+1
                    or not abs(e["value_sum"])<=n or not 0<e["top_sum"]<=n):
                raise ValueError("Inconsistent paired second choices")


def note(d):
    """Always use the last block and report both directions. Never select by effect size."""
    x = d["blocks"][-1]
    opening = x["opening"]
    text = (f"In the last block of {d['run_id']}, {opening['same_target']:,}/{opening['choices']:,} "
            f"opening decisions with alternatives put all {d['trials']} visits on the first move explored.")
    if "early" in d:
        e = d["early"]["blocks"][-1]
        n = e["decisions"]
        text += (f" The second traversal repeated that move {e['repeat']:,}/{n:,} times with the recorded "
                 f"value term and {e['neutral']:,}/{n:,} times with that term set to zero. "
                 f"Removing it prevented {e['changed']:,} repeats and introduced {e['reverse']:,}.")
    return text+" This exploratory replay measures search behavior. It cannot establish a change in playing strength."


def report(d):
    """Overlapping samples are separate rows. Count terminal traversals even at a forced root."""
    run = d["run_id"]
    lines = [f"# What did search change in {run}?", "",
             ("[Exploratory plan and derivation](../../reviews/05-search-diagnostics.md) · "
             f"[Counts](../../../results/search/{run}.json) · [Run](experiment.md) · "
             "[Replay instructions](../../../docs/audit.md#replay-a-search-without-loading-qwen)"), "",note(d),"",
             "## Did the search try a different move?", "",
             (f"We compare {d['trials']} PUCT traversals against the first traversal at that same root. "
             f"Opening means up to the first {d['opening_plies']} moves of each training game, including passes. "
             "Selected means positions actually used for gradient updates. Both subsets overlap with all moves "
             "and can overlap each other. Expert targets are excluded."), "",
             ("N counts decisions with at least two legal actions. All means and fractions use N. Forced choices "
             "are listed separately. Legal and visited count distinct moves on average. Same target means every "
             "visit went to the first edge. Other mass is the mean total variation distance from the one-visit "
             "target. Other move compares the actual sampled action to the first edge. Terminal traversals include "
             "forced positions and can count several paths ending during the same search."), "",
             "| Block | Subset | N | Forced | Legal | Visited | Same target | Other mass | Other move | Terminal traversals |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in d["blocks"]:
        for name in ("all","opening","selected"):
            r = x[name]
            n = r["choices"]
            means = (f"{r['legal']/n:.2f} | {r['visited']/n:.2f} | "
                     f"{r['same_target']:,} ({r['same_target']/n:.1%}) | {r['mass_elsewhere']/n:.2%} | "
                     f"{r['different_action']:,} ({r['different_action']/n:.1%})" if n else "— | — | — | — | —")
            lines.append(f"| {x['block']} | {name} | {n:,} | {r['roots']-n:,} | {means} | {r['terminal']:,} |")
    if "early" in d:
        lines.extend(["","## How did the backed-up value affect the second traversal?", "",
                      f"![Opening search by block](../../../docs/assets/search-{run}.png)", "",
                      ("The observed and modified choices share the same position, noisy prior, first move, "
                      "visit penalty and tie stream. A repeat visits that move again. We remove the scaled "
                      "action value for this choice only. Lost and new repeats show both directions of change. "
                      "Min legal includes every opening decision. Batches counts replayed actor calls. "
                      "The remaining columns use N as above."), "",
                      ("The value v predicts the outcome for the current player. The first return q expresses "
                      "the leaf value from that player's perspective. Max prior is the average probability of "
                      "the most likely legal action after adding exploration noise."), "",
                      "| Block | N | Min legal | Batches | Mean v | Max prior | q > v | Repeats | Without value | Lost | New |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for e in d["early"]["blocks"]:
            n = e["decisions"]
            lines.append(f"| {e['block']} | {n:,} | {e['minimum_legal']} | {e['batches']:,} | "
                         f"{e['value_sum']/n:+.4f} | {e['top_sum']/n:.2%} | {e['positive_gap']:,} | "
                         f"{e['repeat']:,} | {e['neutral']:,} | {e['changed']:,} | {e['reverse']:,} |")
    lines.extend(["","## Limits", "",
                  ("Moves within a game are dependent. The counts describe these exact trajectories. Concentration "
                  "on one root move can coexist with deeper exploration. Changing the second choice does not tell "
                  "us what the next leaf would have returned, what later visits would have done or whether that "
                  "alternative would have won. The [registered match test](../../preregistration.md) stays separate.")])
    return "\n".join(lines)


def chart(d):
    """The first two bars measure a paired second choice. The third uses the full observed budget."""
    from .visuals import CREAM, GREEN, INK, MUTED, PAPER, RUST, Sheet

    s = Sheet(1440,720,PAPER)
    early = d["early"]["blocks"]
    s.label(48,50,"EXPLORATORY   /   OPENING DECISIONS     ·     "+d["run_id"],21,GREEN,True)
    s.label(48,106,"How often did search return to the same move?",43,INK,True,1340)
    s.label(48,150,f"First {d['opening_plies']} moves per game, where at least two actions were legal.",25,MUTED)
    colors = (GREEN,RUST,INK)
    labels = ("Second visit repeats","Repeats without value",f"All {d['trials']} visits on one move")
    for x,label,color in zip((56,482,925),labels,colors,strict=True):
        s.rect(x,187,23,23,color,3)
        s.label(x+36,207,label,24,INK,True,410)
    left,right,base,height = 131,1390,568,314
    step = (right-left)/len(early)
    w = min(90,step*.245)
    for i in range(5):
        y = base-height*i/4
        s.line(left,y,right,y,"#c9d8d2",1.5)
        s.label(69,y+8,f"{i/4:.0%}",22,MUTED,center=True)
    for i,(e,x) in enumerate(zip(early,d["blocks"],strict=True)):
        n = e["decisions"]
        mid = left+(i+.5)*step
        for j,count in enumerate((e["repeat"],e["neutral"],x["opening"]["same_target"])):
            center = mid+(j-1)*1.12*w
            y = base-height*count/n
            if count:
                s.rect(center-w/2,y,w,base-y,colors[j])
            if w>=55:
                s.label(center,y-8,f"{count/n:.1%}",20,colors[j],True,w,True)
        s.label(mid,604,str(e["block"]),23,INK,True,step,True)
    s.label((left+right)/2,639,"Training block",23,MUTED,center=True)
    s.rect(0,662,1440,58,CREAM)
    s.label(48,700,f"All {sum(e['decisions'] for e in early):,} choices are paired. The intervention ends at selection. No game score is predicted.",23,INK,width=1342)
    return s.raster()
