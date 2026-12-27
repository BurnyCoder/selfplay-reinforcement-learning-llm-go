"""Descriptive tree diagnostics, specified after observing the first self-play prefix."""
from collections import Counter

import numpy as np

from .registry import RESULTS
from .verbal import CFG, NAME

PREFIX = RESULTS/"checks"/"language-search-prefix.json"


def record_group(key,group,stats):
    """Retain the observed visit and return vectors used to audit the early summary."""
    return {"key":key,"stats":dict(stats),
            "roots":[{"id":g,"move":m,"visits":d["visits"],"value":d["value"],"q":d["q"]}
                     for g,_,d,m,_ in group]}


def prefix_note(raw):
    """Count ties and compare them to the edge values, without ranking the game's outcome."""
    counts = Counter()
    saved = raw["saved"]
    if raw["run"]!=NAME:
        raise ValueError("Wrong language prefix")
    negative = 0
    for i,turn in enumerate(raw["prefix"],1):
        stats,roots = turn["stats"],turn["roots"]
        if turn["key"]!=["1",roots[0]["id"],i] or len(roots)!=stats["moves"]:
            raise ValueError("Wrong turn or first game")
        singles = ties = 0
        for r in roots:
            n,q = np.asarray(r["visits"]),np.asarray(r["q"])
            if (n.shape!=(82,) or q.shape!=n.shape or n.sum()!=CFG["trials"] or n.min()<0
                    or not n[r["move"]] or not np.isfinite(q).all() or np.abs(q).max()>1):
                raise ValueError("Invalid root in the search prefix")
            ties += int(np.count_nonzero(n==n.max())>1)
            if n.max()==1:
                singles += 1
                negative += int(np.all(q[n>0]<0))
        if (singles!=stats["all_single"] or ties!=stats["visit_tie"]
                or stats["moves"]+stats["simulations"]!=stats["queries"]+stats.get("terminal",0)):
            raise ValueError("Search replay disagrees with saved counts")
        counts.update(stats)
    n = counts["moves"]
    if not n or n!=saved["decisions"] or counts["simulations"]!=saved["simulations"]:
        raise ValueError("Missing or repeated replay row")
    return (f"Before the first update, an independent CPU replay reproduced all {n} moves "
            f"and {counts['simulations']:,} simulations through the {saved['at'][11:19]} UTC save. "
            f"On {counts['all_single']}/{n} turns ({counts['all_single']/n:.1%}), each simulation chose "
            f"a different root move. In {negative} of those turns every visited edge had a negative return "
            f"for the mover. Search averaged {counts['depth_sum']/counts['simulations']:.2f} edges per simulation. "
            "These exploratory measurements describe the starting player.")


def tally(seen,role,rows):
    """Match caching by actor and exact prompt. Hash IDs so a large panel need not retain every token."""
    from hashlib import sha256

    for r in rows:
        key = role,r["prompt"]
        signature = len(r["tokens"])-1,sha256(np.asarray(r["tokens"],dtype="<u4").tobytes()).digest()
        if seen.setdefault(key,signature)!=signature:
            raise ValueError("A frozen actor gave the same prompt different answers")


def response_counts(seen):
    """Count unique model inputs within a single block or match panel."""
    from statistics import median

    lengths = [length for length,_ in seen.values()]
    return {"inputs":len(lengths),"length_sum":sum(lengths),"median_length":median(lengths),
            "maximum_length":max(lengths)}


def language_volume(row):
    """Each training block has one fixed actor. The two matched opponents have separate caches."""
    lines = ["### Explanation lengths at roots and leaves","",
             "| Panel | Distinct actor inputs | Tokens | Median | Longest |",
             "|---|---:|---:|---:|---:|"]
    for field in ("tree_replay","evaluation_trees"):
        for label,s in row.get(field,{}).items():
            name = "Block "+label if field=="tree_replay" else label
            lines.append(f"| {name} | {s['inputs']:,} | {s['length_sum']:,} | "
                         f"{s['median_length']:,g} | {s['maximum_length']:,} |")
    lines.extend(["",("Count each distinct player and prompt once within the row. This counts complete English "
                 "responses at internal search positions as well as played turns. It excludes the terminal token, "
                 "cues, policy and value outputs. A cache hit can fulfill several requests. Different panels may "
                 "reuse a prompt. Total token counts need not equal GPU work.")])
    return "\n".join(lines)


def report(row):
    """Separate simulations from decoder queries, which can include a cached response."""
    out = ["### Independent replay of the tree searches","",
           "| Panel | Searched moves | Simulations | Requests | Terminal leaves | Mean depth | Top visit ties | All visits distinct |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for field in ("tree_replay","evaluation_trees"):
        for label,s in row.get(field,{}).items():
            turns,trials = s["moves"],s["simulations"]
            name = "Block "+label if field=="tree_replay" else label
            if (turns*CFG["trials"]!=trials or s["queries"]+s.get("terminal",0)!=trials+turns
                    or s["depth_sum"]<trials or not 0<=s["all_single"]<=s["visit_tie"]<=turns):
                raise ValueError("Impossible search coverage")
            out.append(f"| {name} | {turns:,} | {trials:,} | {s['queries']:,} | {s.get('terminal',0):,} | "
                       f"{s['depth_sum']/trials:.2f} | {s['visit_tie']/turns:.1%} | {s['all_single']/turns:.1%} |")
    out.extend(["",("The CPU replay used the saved replies, including cache hits, and independently reconstructed "
                "the selected moves, all root visits, average edge returns and training targets. Each search "
                "requests a root prediction. Each simulation then needs either one new leaf prediction or "
                "the exact terminal result. Depth counts edges traversed. A top tie means more than one move "
                "received the maximum number of visits. The final column requires every visit to go to a "
                "different move. The head-to-head counts include both checkpoints. The random opponent never "
                "searches. [Protocol and limitations](../../reviews/48-search-replay.md).")])
    return "\n".join(out)+"\n\n"+language_volume(row)
