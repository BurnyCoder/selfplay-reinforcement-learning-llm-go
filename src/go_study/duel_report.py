"""Display both sides of each scheduled match. Never pool the two inference conditions."""
from .go import coordinate, replay
from .head_to_head import MODES, NAME, batches, summarize
from .value_check import PILOT

LABEL = {"puct":"Search","direct":"Direct"}
OUTCOME = {0:"L",.5:"D",1:"W"}


def compact(d,spec,weights,*,plan=None,source=PILOT.run_id):
    """Check all assignments, independently regenerate boards and recompute each score."""
    name = NAME if plan is None else spec.job.run_id
    if (d["id"]!=name or d["source"]!=source or d["weights"]!=weights
            or d["size"]!=spec.size or d["trials"]!=spec.trials):
        raise ValueError("Wrong pilot or weights")
    rows = []
    if plan is None:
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
        if mode=="puct" and s["games"] and s["losses"]==s["games"]:
            lines.append(f"With search on both sides, trained Qwen lost all {s['games']} games "
                         "to its starting checkpoint.")
            continue
        record = " / ".join(str(s[key]) for key in ("wins","draws","losses"))
        label = "With search" if mode=="puct" else "Without search"
        lines.append(f"{label} the trained player scored {s['points']:g}/{s['games']} points "
                     f"({s['score']:.2f}%, wins / draws / losses = {record}).")
    scores = [d["scores"][mode]["score"] for mode in MODES]
    if max(scores)<50:
        lines.append("The initial checkpoint scored higher in both modes.")
    elif min(scores)>50:
        lines.append("The trained checkpoint scored higher in both modes.")
    return " ".join(lines)+" This comparison uses one development seed."


def pass_counts(d):
    """Count passes by side on complete game histories. The fixed moves belong to neither network."""
    counts = {}
    for g in d["games"]:
        start = len(d["openings"][g["opening_id"]])
        for ply,move in enumerate(g["moves"][start:],start):
            side = 1 if ply%2==0 else -1
            key = g["mode"],"trained" if side==g["color"] else "initial",side
            passed,total = counts.get(key,(0,0))
            counts[key] = passed+int(move==d["size"]**2),total+1
    return counts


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
    from .captures import table as capture_table
    from .endings import note as endings_note
    from .first_moves import table as opening_moves
    from .opening_sensitivity import table
    from .reports import resources, save

    title = "Did the trained player beat its starting checkpoint?"
    asset,design,scores = "head-to-head","16-head-to-head","checks/head-to-head"
    method = "head-to-head"
    archive = ""
    if d.get("key"):
        from .reports import HUB

        asset,design,method = d["id"],"17-recovery-matches","follow-up-games"
        scores = "challenges/"+asset
        title = f"{d['label']} against its starting player"
        archive = (f" [Complete game archive]({HUB}/resolve/main/runs/{d['source']}/{d['archive']}). "
                   f"Training through this export used {d['updates']:,} optimizer updates.")
    lines = ["# "+title,"",note(d),"",
             f"![Every paired game from the trained side](../../../docs/assets/{asset}.png)","",
             ("Each game uses the same two [checkpoint exports](../"+d["source"]+"/experiment.md). "
              f"Both players get {d['trials']} search traversals per turn or both play directly. "
              "Each opening is played twice per mode, swapping colors. One win earns a point and a draw earns half. "
              f"All columns score the trained checkpoint. [Exploratory design](../../reviews/{design}.md) · "
              f"[Reproduction](../../../docs/audit.md#{method}) · [Raw scores](../../../results/{scores}.json)."
              +archive),"",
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
    lines += ["",*table(d),*opening_moves(d),*capture_table(d)]
    counts = pass_counts(d)
    lines += ["","## Passes after the opening","",
              ("This check was added after seeing the original pilot results. It counts every pass, including "
               "a forced pass and the passes ending each game, over all moves by that player after the "
               "opening. Longer games contribute more turns. The two checkpoints reach different boards. "
               "These fractions cannot establish what caused a loss."),"",
              "| Mode | Checkpoint | Black passes / turns | White passes / turns |","|---|---|---:|---:|"]
    for mode in MODES:
        for actor in ("initial","trained"):
            ratios = [f"{p}/{n} ({100*p/n:.1f}%)" for p,n in (counts[mode,actor,c] for c in (1,-1))]
            lines.append(f"| {LABEL[mode]} | {actor.title()} | "+" | ".join(ratios)+" |")
    if d.get("endings"):
        lines += ["","## Winning second passes","",endings_note(d),
                  "","[Post hoc design and checks](../../reviews/28-endings.md)","",
                  "| Mode | Opening | Trained color | Turn | Observed points | If ended |",
                  "|---|---:|---|---:|---:|---:|"]
        for mode, row in d["endings"].items():
            for e in row["changes"]:
                color = "Black" if e["color"]==1 else "White"
                lines.append(f"| {LABEL[mode]} | {e['opening']+1} | {color} | {e['ply']+1} | "
                             f"{e['observed']:g} | {e['alternative']:g} |")
        if not any(r["changes"] for r in d["endings"].values()):
            lines[-2:] = ["No individual result changed."]
    lines += ["",f"Last evaluation process elapsed time {d['resources']['elapsed_s']/60:.1f} min. "+resources(d)]
    save(folder/"experiment.md","\n".join(lines))
    save(folder/"learnings.md","# What did the comparison show?\n\n"+note(d)+
         " Scores above half favor the trained player and those below half favor the starting player. "
         "Each mode uses the same openings. A difference could reflect an error specific to one opponent. "
         "The [fixed opponents](../../preregistration.md#matches-and-leakage) test a different question. "
         "[All games and exclusions](experiment.md)")
