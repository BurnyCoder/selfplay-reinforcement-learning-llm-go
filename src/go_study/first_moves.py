"""Compare decisions by the two Black players on identical pre-move histories.

Every scheduled opening has even length. Use every pair and describe the first
scheduled example, irrespective of the subsequent result. See reports/reviews/23-openings.md.
"""
import numpy as np

from .go import coordinate, replay
from .head_to_head import ARCHIVE, NAME, RESULT
from .records import read_json, read_lines, write_json
from .registry import LOCAL, RESULTS, digest

FOLDER = RESULTS/"first-moves"


def validate_choice(s,r,n,a):
    """Use one selection check for opening and later-game moves from either color."""
    p,v,q = (np.asarray(r[k]) for k in ("policy","visits","q"))
    if (r["legal"]!=list(s.placements) or not s.legal[a]
            or any(x.shape!=s.legal.shape or not np.isfinite(x).all() for x in (p,v,q))
            or not -1<=r["value"]<=1 or not np.isclose(p.sum(),1.) or (p<0).any()
            or p[~s.legal].any() or v[~s.legal].any() or not np.issubdtype(v.dtype,np.integer)
            or v.sum()!=n or (v<0).any() or (np.abs(q)>1).any() or q[v==0].any()):
        raise ValueError("Invalid policy, value or traversal record")
    rank = v if n else p
    if rank[a]!=rank.max():
        raise ValueError("Recorded move failed the selection rule")
    return p,v,q,rank


def describe(d,roots):
    """Check compact evidence against audited games. Show action values only on visited edges."""
    if d["id"]!=roots["id"] or d["sha256"]!=roots["sha256"]:
        raise ValueError("Wrong checkpoint match or archive")
    rows = []
    for g,r in zip(d["games"],roots["roots"],strict=True):
        i,mode = g["opening_id"],g["mode"]
        h = d["openings"][i]
        s = replay(d["size"],h)
        a = g["moves"][len(h)]
        n = d["trials"] if mode=="puct" else 0
        trained = g["color"]==1
        if (s.turn!=1 or g["moves"][:len(h)]!=h or r["opening_id"]!=i or r["mode"]!=mode
                or a!=r["move"]
                or r["role"]!=("player" if trained else "start")):
            raise ValueError("Wrong starting history, actor or choice")
        p,v,q,rank = validate_choice(s,r,n,a)
        top = int(p.argmax())
        rows.append({"i":i,"mode":mode,"side":"Trained" if trained else "Initial","board":list(s.rows),
                     "action":a,"move":coordinate(s.size,a),"value":r["value"],"p":float(p[a]),
                     "top":coordinate(s.size,top),"top_p":float(p[top]),"top_visits":int(v[top]),
                     "visits":int(v[a]),"q":float(q[a]) if v[a] else None,
                     "counts":r["visits"],"ties":int(np.count_nonzero(rank==rank[a]))})
    return rows


def extract(d,path):
    """Retain opening outputs and selected actual decisions, with one archive check."""
    from .captures import scan
    from .evaluation import audit_match

    if digest(path)!=d["sha256"]:
        raise ValueError("Checkpoint archive hash mismatch")
    _, wanted = scan(d)
    roots, examples = [], {}
    keys = ("policy","value","q","visits","legal","role")
    for j,(g,saved) in enumerate(zip(read_lines(path),d["games"],strict=True)):
        if g["run_id"]!=d["id"] or any(g[k]!=v for k,v in saved.items() if k!="board"):
            raise ValueError("Different game or ordering")
        audit_match(g)
        first = g["decisions"][0]
        record = {k:first[k] for k in keys}
        for outcome,(game,ply) in wanted.items():
            if game==j:
                choice = g["decisions"][ply-1-len(g["opening"])]
                examples[outcome] = {"game":game,"ply":ply,**{k:choice[k] for k in keys}}
        roots.append(dict(record,mode=g["mode"],opening_id=g["opening_id"],move=g["moves"][len(g["opening"])]))
    return {"id":d["id"],"sha256":d["sha256"],"roots":roots,"captures":examples}


def run(name,folder=None):
    """Rebuild from the checked local matches or verify the public release without a model."""
    from .challenges import completed
    from .duel_report import compact
    from .head_to_head import source

    if name==NAME:
        spec,weights,_ = source()
        d = compact(read_json(RESULT),spec,weights)
    else:
        d = next((x for x in completed() if x["id"]==name),None)
        if not d:
            raise ValueError("Unknown checkpoint comparison")
    roots = extract(d,(folder or LOCAL/d["source"])/d.get("archive",ARCHIVE))
    from .captures import describe as analyze_captures

    result = describe(d,roots)
    analyze_captures(d,roots["captures"])
    target = FOLDER/(name+".json")
    if folder is None:
        write_json(target,roots)
    elif read_json(target)!=roots:
        raise ValueError("Different opening decisions")
    return {"id":name,"decisions":len(result),"example":note(result)}


def note(rows):
    """Count how often each player's first choice recurs, even if it is unusual."""
    parts = []
    for actor in ("Initial","Trained"):
        turns = [r for r in rows if r["side"]==actor and r["mode"]=="puct"]
        first = turns[0]
        count = sum(r["move"]==first["move"] for r in turns)
        label = "starting" if actor=="Initial" else "trained"
        parts.append(f"The {label} player chose {first['move']} ({first['p']:.2%} policy probability, "
                     f"{first['visits']} visits, mean return {first['q']:+.3f}). "
                     f"It played that move on {count}/{len(turns)} openings as Black.")
    return "Both players had the same first opening as Black in separate games with search. "+" ".join(parts)


def table(d):
    """Expose the full denominator for both modes. Keep Black's game result separate from the chosen move."""
    rows = d.get("first_moves")
    if not rows:
        return []
    lines = ["","## Black on the same board","",note(rows),"",
             ("Each pair uses the identical history before Black acts. Prior is the probability of the played "
              "move before search. Top names a maximum-probability legal move. The value predicts the result "
              "before search. Return averages the visited continuations for the chosen move. A dash means "
              "no search. Ties counts moves sharing the highest visit count or the highest probability in "
              "direct play. A move alone cannot explain the final result. "
              "[Checks and limitations](../../reviews/23-openings.md) · "
              f"[Recorded vectors](../../../results/first-moves/{d['id']}.json)."),"",
             "| Opening | Mode | Black | Value | Top | Played | Prior | Visits | Return | Ties |",
             "|---:|---|---|---:|---|---|---:|---:|---:|---:|"]
    for r in sorted(rows,key=lambda x:(x["i"],x["mode"]=="direct",x["side"])):
        stats = f"{r['visits']} | {r['q']:+.3f}" if r["visits"] else "— | —"
        mode = "Search" if r["mode"]=="puct" else "Direct"
        lines.append(f"| {r['i']+1} | {mode} | {r['side']} | {r['value']:+.3f} | {r['top']} | "
                     f"{r['move']} | {r['p']:.2%} | {stats} | {r['ties']} |")
    return lines
