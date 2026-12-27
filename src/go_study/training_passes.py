"""Post hoc pilot analysis. The training sample and actual games have different denominators.

See reports/reviews/19-pass-targets.md. No network calls, edits to actions or data selection.
"""
from .records import read_json, write_json
from .registry import LOCAL, RESULTS
from .root_visits import DEPTH, inspect
from .value_check import PILOT

FILE = RESULTS/"checks"/"training-passes.json"
SIDES = ("black","white")
GROUPS = ("all","opening","won")


def count(games,selected):
    """Count each selected turn once per applicable group. Pass is the last action."""
    rows = {side:{k:{"choices":0,"passes":0,"visits":0} for k in GROUPS} for side in SIDES}
    forced = 0
    for g in games:
        for i,(move,d) in enumerate(zip(g["moves"],g["decisions"],strict=True)):
            if f"{g['id']}/{i}" not in selected:
                continue
            if len(d["legal"])==1:
                forced += 1
                continue
            # The outcome sign is Black-relative. The odd plies (zero indexed) belong to White.
            side = SIDES[i%2]
            for group,include in (("all",True),("opening",i<DEPTH),("won",g["winner"]==1-2*(i%2))):
                if include:
                    cell = rows[side][group]
                    cell["choices"] += 1
                    cell["passes"] += move==g["size"]**2
                    cell["visits"] += d["visits"][-1]
    return dict(rows,forced=forced)


def validate(r,examples,trials):
    """Subsets can overlap. Their pass and non-pass counts cannot exceed their parent."""
    if r["forced"]<0 or r["forced"]+sum(r[s]["all"]["choices"] for s in SIDES)!=examples:
        raise ValueError("Incomplete training sample")
    for s in SIDES:
        whole = r[s]["all"]
        for k in GROUPS:
            row = r[s][k]
            n,p,v = (row[t] for t in ("choices","passes","visits"))
            if not (0<=p<=n<=whole["choices"] and p<=v<=n*trials-(n-p)
                    and 0<=whole["passes"]-p<=whole["choices"]-n
                    and 0<=whole["visits"]-v<=(whole["choices"]-n)*trials):
                raise ValueError("Inconsistent choices, played passes or pass labels")


def check(d):
    """Check all block identities before including saved counts in a publication."""
    run = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    if (d["run_id"]!=PILOT.run_id or d["trials"]!=run["config"]["trials"] or d["opening_plies"]!=DEPTH):
        raise ValueError("Different pilot or search")
    for b,r in zip(run["training"]["blocks"],d["blocks"],strict=True):
        if (r["block"],r["sha256"],r["selection"])!=(b["block"],b["raw_sha256"],b["selection_sha256"]):
            raise ValueError("Different game or selection")
        validate(r,b["examples"],d["trials"])


def run(folder=None):
    """Reconstruct visits, masks, actual sample and outcomes from checksummed trajectories."""
    record = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    d = inspect(folder or LOCAL/PILOT.run_id,record,selected_measure=count)
    check(d)
    if folder is None:
        write_json(FILE,d)
    elif read_json(FILE)!=d:
        raise ValueError("Different pass exposure")
    return d


def cell(d,r):
    """Show the observed move fraction and the mean probability in the policy label."""
    n = r["choices"]
    return f"{r['passes']}/{n} · {r['visits']/(n*d['trials']):.1%}" if n else "—"


def note(d):
    """Separate an observed association from a causal explanation for the match outcome."""
    first,last = (r["white"] for r in (d["blocks"][0],d["blocks"][-1]))
    a,b,w = first["all"],last["all"],last["won"]
    return (f"Among the pilot's training positions with a legal placement, White passed on "
            f"{a['passes']:,}/{a['choices']:,} turns in the first block and {b['passes']:,}/{b['choices']:,} "
            f"in the last. Even in White victories in the last block, {w['passes']:,}/{w['choices']:,} "
            f"selected White turns were passes. Search assigned pass {w['visits']/(w['choices']*d['trials']):.1%} "
            "of visits on those turns. A win label alone would retain many passes.")


def report(d):
    """Every block is shown, including intervals in which the pass rate fell."""
    lines = ["# Passes in the actual post-trained pilot sample",note(d),
             ("Each cell shows **passes played / selected turns · search target probability of pass**. "
             f"The probability is the share of the {d['trials']} root visits assigned to pass, averaged over "
             "those turns. Exclude turns with no legal placement. A dash means no eligible turns. "
             f"Opening means the first {d['opening_plies']} moves of each training game, counting both sides. "
             "Won means the player to move ultimately won. These subsets can overlap. Longer games can "
             "contribute more turns. Games, moves and consecutive blocks are dependent."),
             ("[Reproduce](../../../docs/audit.md#passes-in-training) · [Data](../../../results/checks/training-passes.json) "
             "· [Interpretation and limits](../../reviews/19-pass-targets.md) · [Pilot](experiment.md)")]
    for s in SIDES:
        lines.extend([f"## {s.title()}","| Block | All choices | Opening | Won |\n|---:|---:|---:|---:|\n"+
                      "\n".join(f"| {r['block']} | "+" | ".join(cell(d,r[s][k]) for k in GROUPS)+" |"
                                for r in d["blocks"])])
    return "\n\n".join(lines)
