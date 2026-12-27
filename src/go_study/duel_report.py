"""Display both sides of each scheduled match. Never pool the two inference conditions."""
from .go import coordinate, replay
from .head_to_head import MODES, NAME, batches, summarize
from .value_check import PILOT

LABEL = {"puct":"Search","direct":"Direct"}
OUTCOME = {0:"L",.5:"D",1:"W"}


def compact(d,spec,weights):
    """Check all assignments, independently regenerate boards and recompute each score."""
    if (d["id"]!=NAME or d["source"]!=PILOT.run_id or d["weights"]!=weights
            or d["size"]!=spec.size or d["trials"]!=spec.trials):
        raise ValueError("Wrong pilot or weights")
    rows = []
    plan = batches(spec.size)
    openings = [row["opening"] for row in plan[0][1]]
    assignments = ((mode,g) for mode,group in plan for g in group)
    for (mode,g),r in zip(assignments,d["games"],strict=True):
        moves = r["moves"]
        if (r["mode"]!=mode or r["opening_id"]!=g["opening_id"] or r["color"]!=g["color"]
                or moves[:len(g["opening"])]!=g["opening"]):
            raise ValueError("Changed opening or mode")
        state = replay(spec.size,moves)
        if not state.done or r["margin"]!=state.margin or r["points"]!=(1+state.winner*r["color"])/2:
            raise ValueError("Wrong terminal score")
        rows.append({**r,"board":list(state.rows)})
    skip = d["overlap"]["families"]
    if (sorted(set(skip))!=skip or not set(skip)<=set(range(len(openings)))
            or d["overlap"]["remaining"]!=len(openings)-len(skip)
            or d["scores"]!=summarize(rows,[]) or d["sensitivity"]!=summarize(rows,skip)):
        raise ValueError("Incorrect comparison totals")
    return dict(d,games=rows,openings=openings)


def note(d):
    """Use points and counts. A single training seed cannot support a population inference."""
    lines = []
    for mode in MODES:
        s = d["scores"][mode]
        lines.append(f"{LABEL[mode]} play gave the trained player {s['points']:g}/{s['games']} points "
                     f"({s['score']:.2f}%, {s['wins']} wins, {s['draws']} draws, {s['losses']} losses).")
    return " ".join(lines)+" This comparison uses one development seed."


def figure(d):
    """Place outcomes of both colors in aligned columns and label every cell without relying on color."""
    from .visuals import CREAM, GREEN, INK, MINT, MUTED, PAPER, RUST, Sheet

    s = Sheet(1440,564,CREAM)
    s.rect(0,0,1440,110,INK)
    s.label(42,41,"DEVELOPMENT    /    TRAINED PLAYER AGAINST ITS INITIAL WEIGHTS",21,MINT,True)
    s.label(42,85,"Does the trained player win when the colors swap?",34,PAPER,True)
    s.label(43,157,"Opening",21,INK,True)
    cell = 960/len(d["openings"])
    for i in range(len(d["openings"])):
        s.label(283+(i+.5)*cell,157,str(i+1),19,MUTED,True,center=True)
    s.label(1336,157,"Points",21,INK,True,center=True)
    for j,(mode,side) in enumerate((m,c) for m in MODES for c in (1,-1)):
        y = 179+j*67+(j//2)*18
        color = "Black" if side==1 else "White"
        s.label(43,y+34,LABEL[mode]+"  /  "+color,23,INK,True)
        rows = [r for r in d["games"] if r["mode"]==mode and r["color"]==side]
        for i,r in enumerate(rows):
            x,p = 283+i*cell,r["points"]
            s.rect(x+3,y,cell-6,52,{0:RUST,.5:MUTED,1:GREEN}[p],7)
            s.label(x+cell/2,y+34,OUTCOME[p],22,PAPER,True,center=True)
        s.label(1336,y+34,f"{sum(r['points'] for r in rows):g} / {len(rows)}",22,INK,True,center=True)
    s.label(43,508,"W = win   ·   D = draw   ·   L = loss     /     1, ½ or 0 points for the trained player",22,INK,True)
    s.label(43,543,"Each column uses one opening in all four games. Rows name the trained player’s color.",20,MUTED)
    return s.raster()


def write(d,folder):
    """Keep opening-level evidence and the overlap sensitivity next to the experiment."""
    from .reports import resources, save

    lines = ["# Did the trained player beat its starting checkpoint?","",note(d),"",
             "![Every paired game from the trained side](../../../docs/assets/head-to-head.png)","",
             ("Each game uses the same two [post-trained pilot exports](../"+d["source"]+"/experiment.md). "
              f"Both players get {d['trials']} search traversals per turn or both play directly. "
              "Each opening is played twice per mode, swapping colors. One win earns a point and a draw earns half. "
              "All columns score the final checkpoint. [Exploratory design](../../reviews/16-head-to-head.md) · "
              "[Reproduction](../../../docs/audit.md#head-to-head) · [Raw scores](../../../results/checks/head-to-head.json)."),"",
             "| Mode | Black points | White points | Total | Score | After overlap exclusion |",
             "|---|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        s,t = d["scores"][mode],d["sensitivity"][mode]
        half = s["games"]//2
        filtered = f"{t['points']:g}/{t['games']}" if t["games"] else "Undefined"
        lines.append(f"| {LABEL[mode]} | {s['black']:g}/{half} | {s['white']:g}/{half} | "
                     f"{s['points']:g}/{s['games']} | {s['score']:.2f}% | {filtered} |")
    lines += ["",(f"{d['overlap']['remaining']} of {len(d['openings'])} opening families remain after exclusion. "
              "The main scores retain every game. W, D and L denote win, draw and loss for the trained player."),"",
              "| Opening | Initial moves | Search Black | Search White | Direct Black | Direct White |",
              "|---|---|---|---|---|---|"]
    for i,h in enumerate(d["openings"]):
        moves = " ".join(coordinate(d["size"],x) for x in h)
        outcomes = [OUTCOME[r["points"]] for r in d["games"] if r["opening_id"]==i]
        lines.append(f"| {i+1} | {moves} | "+" | ".join(outcomes)+" |")
    lines += ["",f"Last evaluation process elapsed time {d['resources']['elapsed_s']/60:.1f} min. "+resources(d)]
    save(folder/"experiment.md","\n".join(lines))
    save(folder/"learnings.md","# What did the comparison show?\n\n"+note(d)+
         " Scores above half favor the trained player and those below half favor the starting player. "
         "Each mode uses the same openings. A difference could reflect an error specific to one opponent. "
         "The [fixed opponents](../"+d["source"]+"/experiment.md#matched-evaluation) test a different question. "
         "[All games and exclusions](experiment.md)")
