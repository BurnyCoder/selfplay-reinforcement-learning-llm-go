"""Decompose the pilot's terminal scores using the prediction in reports/reviews/14-drawn-games.md."""
from collections import Counter

from .go import KOMI, coordinate, geometry, regions, replay, verify_replay
from .records import read_json, read_lines, write_json
from .registry import LOCAL, RESULTS, digest
from .value_check import PILOT
from .value_check import RESULT as VALUES

RESULT = RESULTS/"checks"/"pilot-draws.json"
FIRST,LAST = 8,16


def components(game):
    """Count stones and the two colors of area separately under https://tromp.github.io/go.html."""
    moves,n = game["moves"],game["size"]
    end = replay(n,moves)
    full,neighbors,_ = geometry(n)
    empty = [0,0]
    free = full ^ (end.black | end.white)
    for group,border in regions(free,neighbors):
        owners = [i for i,stones in enumerate(end.stones) if stones & border]
        if len(owners)==1:
            empty[owners[0]] += group.bit_count()
    turns = [len(moves[i::2]) for i in range(2)]
    passes = [moves[i::2].count(n*n) for i in range(2)]
    placed = [turns[i]-passes[i] for i in range(2)]
    removed = [placed[i]-end.stones[i].bit_count() for i in range(2)]
    # The number placed equals the number surviving plus all removals, including self-captures.
    margin = (turns[0]-turns[1]+passes[1]-passes[0]+removed[1]-removed[0]+empty[0]-empty[1]-KOMI[n])
    if (min(removed)<0 or margin!=game["margin"] or margin!=end.margin or end.winner!=game["winner"]
            or margin!=verify_replay(n,moves)):
        raise ValueError("Inconsistent terminal margin")
    return {"turns":turns,"passes":passes,"placed":placed,"removed":removed,"empty":empty,
            "unclaimed":free.bit_count()-sum(empty),"margin":margin}


def count(games,order):
    """Count games once. Count selected positions separately, preserving each game's multiplicity."""
    by_game = Counter(item.rsplit("/",1)[0] for item in order)
    stats = dict.fromkeys(("games","draws","no_removals","no_empty","neither","unclaimed",
                           "selected_draws","black_passes","white_passes","moves"),0)
    examples = {}
    for g in games:
        score = components(g)
        stats["games"] += 1
        stats["moves"] += len(g["moves"])
        stats["black_passes"] += score["passes"][0]
        stats["white_passes"] += score["passes"][1]
        if score["margin"]:
            continue
        stats["draws"] += 1
        stats["selected_draws"] += by_game[g["id"]]
        stats["unclaimed"] += score["unclaimed"]
        intact,unowned = not any(score["removed"]),not any(score["empty"])
        stats["no_removals"] += intact
        stats["no_empty"] += unowned
        stats["neither"] += intact and unowned
        kind = "both" if intact and unowned else "other"
        if kind not in examples:
            examples[kind] = {**score,"id":g["id"],"size":g["size"],"moves":g["moves"]}
    return {**stats,"selected":len(order),"examples":examples}


def decision(rows):
    """Test a strict majority only after the final block of the same pilot."""
    if len(rows)>LAST or [r["block"] for r in rows]!=list(range(1,1+len(rows))):
        raise ValueError("Incomplete sequence of pilot blocks")
    sample = rows[FIRST-1:]
    total = sum(r["draws"] for r in sample)
    hit = sum(r["neither"] for r in sample)
    status = "pending"
    if len(rows)==LAST:
        status = "unassessable" if not total else "supported" if 2*hit>total else "contradicted"
    return {"status":status,"draws":total,"neither":hit}


def check(d,values):
    """Require the same exact sample as the value analysis before including it in a report."""
    if d["run_id"]!=PILOT.run_id or values["run_id"]!=PILOT.run_id or not d["blocks"]:
        raise ValueError("Wrong pilot")
    for row,v in zip(d["blocks"],values["blocks"],strict=True):
        if (any(row[k]!=v[k] for k in ("block","sha256","games","draws")) or row["moves"]!=v["positions"]
                or not 0<=row["neither"]<=min(row["no_removals"],row["no_empty"])
                or max(row["no_removals"],row["no_empty"])>row["draws"]
                or row["no_removals"]+row["no_empty"]-row["neither"]>row["draws"]
                or not 0<=row["selected_draws"]<=row["selected"]<=row["moves"]):
            raise ValueError("Draw counts differ from the pilot")
    if decision(d["blocks"])!=d["prediction"]:
        raise ValueError("Wrong prediction status")


def run(folder=None):
    """Replay the exact prefix already verified, selected and pinned by pilot-values."""
    base = folder or LOCAL/PILOT.run_id
    values = read_json(VALUES)
    rows = []
    for v in values["blocks"]:
        block = v["block"]
        path = base/f"blocks/{block:02d}.jsonl.zst"
        name = f"blocks/{block:02d}.selection.json"
        if digest(path)!=v["sha256"] or digest(base/name)!=values["metadata"][name]:
            raise ValueError("Pilot game or selection changed")
        rows.append({"block":block,"sha256":v["sha256"],**count(read_lines(path),read_json(base/name))})
    d = {"run_id":PILOT.run_id,"blocks":rows,"prediction":decision(rows)}
    check(d,values)
    if folder is not None:
        if read_json(RESULT)!=d:
            raise ValueError("Draw analysis differs from the publication")
    else:
        if RESULT.exists() and (previous:=read_json(RESULT)["blocks"])!=rows[:len(previous)]:
            raise ValueError("Earlier draw counts changed")
        write_json(RESULT,d)
    return d


def examples(rows):
    """Preserve the first game per category across all blocks, including the descriptive prefix."""
    found = {}
    for row in rows:
        for key,example in row["examples"].items():
            found.setdefault(key,example)
    return found


def note(d):
    """Distinguish the descriptive prefix from the prediction about later blocks."""
    rows = d["blocks"]
    pred = decision(rows)
    draws = sum(r["draws"] for r in rows)
    hit = sum(r["neither"] for r in rows)
    return (f"Across the post-trained pilot blocks, {hit:,} of {draws:,} drawn games ended without a stone removed "
            f"or a point of empty territory awarded. The separate prediction for blocks {FIRST}–{LAST} "
            f"is **{pred['status']}** ({pred['neither']:,} qualifying draws among {pred['draws']:,} "
            "observed in that window).")


def report(d):
    """Give integer denominators and preserve blocks without any draws."""
    lines = ["## Recorded results","",note(d),"",
             ("| Block | Games | Moves | Passes B / W | Draws | No removals | No awarded empties | "
              "Both | Mean unclaimed per draw | Zero targets / selected |"),
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in d["blocks"]:
        mean = f"{b['unclaimed']/b['draws']:.2f}" if b["draws"] else "—"
        lines.append(f"| {b['block']} | {b['games']} | {b['moves']:,} | {b['black_passes']} / "
                     f"{b['white_passes']} | {b['draws']} | {b['no_removals']} | {b['no_empty']} | "
                     f"{b['neither']} | {mean} | {b['selected_draws']:,} / {b['selected']:,} |")
    lines += ["",("Passes include the final two and cover all games. The next four counts and mean concern "
                   "draws. Each selected move from a draw has value target zero. The last column counts "
                   "positions, so games with more moves can contribute more labels."),"",
              ("[Counts and example histories](../../results/checks/pilot-draws.json) · "
               "[Replay code](../../src/go_study/draw_scores.py)")]
    for key,ex in examples(d["blocks"]).items():
        label = "both conditions" if key=="both" else "at least one removal or awarded point"
        moves = " ".join(coordinate(ex["size"],m) for m in ex["moves"])
        lines += ["",f"### Example game with {label}","",(f"`{ex['id']}`. Black plays first. "
                  f"The moves alternate, including passes. {moves}")]
        if key=="both":
            from .draw_video import transcript

            lines += ["",transcript(ex)]
    return "\n".join(lines)


def figure(d):
    """Show the first terminal board of each kind with both players' actual arithmetic."""
    from .visuals import CREAM, GREEN, INK, MINT, MUTED, PAPER, Sheet, board

    s = Sheet(height=610)
    s.rect(0,0,1440,112,INK)
    s.label(42,40,"DEVELOPMENT    /    SELF-PLAY DRAWS",20,MINT,True)
    s.label(42,84,"How did the two sides finish level?",34,PAPER,True)
    s.label(932,75,"First saved game in each category",23,CREAM,False,464)
    found = examples(d["blocks"])
    for start,key,label in [(36,"both","Extra stones offset komi"),(732,"other","Removals or empty territory")]:
        s.rect(start,138,672,416,PAPER,14)
        s.label(start+20,177,label,25,INK,True,423)
        if key not in found:
            s.label(start+20,234,"No example recorded.",23,MUTED)
            continue
        ex = found[key]
        n = ex["size"]
        end = replay(n,ex["moves"])
        s.label(start+458,176,ex["id"].split("/",1)[1],19,GREEN,True,190)
        board(s,start+19,200,326,{"board":end.rows})
        stones = [v.bit_count() for v in end.stones]
        total = [stones[i]+ex["empty"][i]+i*KOMI[n] for i in range(2)]
        recalculated = components(ex|{"winner":0})
        if total[0]!=total[1] or any(ex[k]!=v for k,v in recalculated.items()):
            raise ValueError("Invalid drawn position")
        x = start+375
        s.label(x+182,225,"Black",19,MUTED,True,center=True)
        s.label(x+256,225,"White",19,MUTED,True,center=True)
        rows = [("Placed",ex["placed"]),("Removed",ex["removed"]),("Stones left",stones),
                ("Empty pts",ex["empty"]),("Komi",[0,KOMI[n]]),("Total",total)]
        for j,(name,values) in enumerate(rows):
            y = 262+40*j
            if j in (2,5):
                s.line(x,y-27,x+288,y-27,"#b8cfc6",1.3)
            color = GREEN if j==5 else INK
            s.label(x,y,name,20,color,j in (2,5))
            for col,num in enumerate(values):
                s.label(x+182+74*col,y,str(num),22,color,j in (2,5),center=True)
        s.label(x,512,f"{ex['unclaimed']} unclaimed points",19,MUTED)
    s.label(44,591,"Final board after two passes. Total = stones left + awarded empty points + komi. "
            "Unclaimed points score for neither side.",21,INK,False,1350)
    return s.raster()
