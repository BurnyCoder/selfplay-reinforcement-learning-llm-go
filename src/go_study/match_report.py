"""One matched opening and six equal-scale opponent comparisons per completed evaluation.

Display both the scores and their changes, with the original endpoints available
separately. See reports/reviews/12-paired-examples.md for the sampling rule.
"""
from .analysis import SETTINGS
from .ledger import MODES
from .root_visits import DEPTH
from .visuals import CREAM, GREEN, INK, MINT, MUTED, PAPER, RUST, Sheet, board

LABELS = {"tactical":"Tactical","uct":"UCT","uniform":"Uniform","eye":"Eye",
          "kata8":"KataGo 8","kata64":"KataGo 64"}
HEIGHT = 1060


def note(notes):
    """Report hypothetical point changes as a count on the actual schedule only."""
    games = sum(sum(r["counts"].values()) for r in notes["passes"])
    changes = notes["changes"]
    flips = sum(1-r["actual_points"] for r in changes)
    return (f"Taking the first winning second pass for Qwen would have changed {len(changes)} of {games} "
            f"pilot matches and added {flips:g} points across the scheduled games. This hypothetical "
            "total combines both checkpoints and modes. Official scores use the original moves.")


def overview(notes,ev):
    """Report separate all-setting totals for each mode, including raw pass denominators."""
    lines = [("Each record below combines both colors and all six opponent settings by game. "
             "KataGo appears twice here. These counts describe the games and do not replace the "
             "opponent-weighted panels. Pass counts cover early Qwen turns with a legal placement, "
             "pooled across settings. Longer continuations can supply more eligible turns.")]
    for mode,label in MODES.items():
        for stage in ("start","final"):
            settings = ev["scores"][mode][stage]["opponents"].values()
            groups = [r for r in notes["behavior"] if r["mode"]==mode and r["checkpoint"]==stage]
            w,d,l = (sum(r[key] for r in settings) for key in ("wins","draws","losses"))
            sides = []
            for side in ("black","white"):
                passed,choices = (sum(r[side][key] for r in groups) for key in ("early_passes","early"))
                sides.append(f"{side.title()} {passed}/{choices}" if choices else f"{side.title()} unavailable")
            lines.append(f"- {label}, {stage} weights · W/D/L {w}/{d}/{l} · early passes as "+" and ".join(sides)+".")
    return lines[0]+"\n\n"+"\n".join(lines[1:])


def report(row):
    """Every example comes from the same opening, including the scheduled interim check if present."""
    notes,run = row["paired"],row["id"]
    lines = ["## The same opening before and after training","",
             f"![Opponent scores and paired board decisions](../../../docs/assets/match-{run}.png)","",
             ("Each example is the first decision by Black against the tactical bot. The first opening "
              "in the [schedule](../../reviews/12-paired-examples.md) fixes the input. The visit count "
              "applies only to search. Prior is the network probability of the played move. Value is the "
              "estimated signed result. The actual Black margin includes komi. A result depends on the "
              "whole continuation, so this example has no unique best-move label."),"",
             "```text",notes["prompt"].rstrip(),"```","",
             "| Mode | Weights | Played | Prior | Visits | Value | Black margin | Points |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for d in notes["moves"]:
        visits = "—" if d["visits"] is None else d["visits"]
        lines.append(f"| {MODES[d['mode']]} | {d['checkpoint']} | {d['action']} | {d['probability']:.3%} | "
                     f"{visits} | {d['value']:+.4f} | {d['margin']:+d} | {d['actual_points']:g} |")
    lines += ["","## How often did Qwen pass?","",overview(notes,row["evaluation"]),"",
              ("Each fraction counts passes over Qwen turns with a legal placement. B and W indicate "
               f"Qwen's color. Early covers the first {DEPTH} individual moves by either side after "
               "the assigned opening. All includes that window. A dash means no eligible turns. "
               "Forced counts passes with no legal placement across both colors. Mean moves counts "
               "all turns by both players after the opening, including passes. Longer games can "
               "supply more decisions. [Definition and interpretation](../../reviews/15-early-passes.md)."),"",
              "| Opponent | Mode | Weights | Games | Mean moves | Early B | Early W | All B | All W | Forced |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in notes["behavior"]:
        ratios = []
        for num,den in (("early_passes","early"),("passes","choices")):
            for d in (group["black"],group["white"]):
                ratios.append(f"{d[num]}/{d[den]}" if d[den] else "—")
        lines.append(f"| {LABELS[group['opponent']]} | {MODES[group['mode']]} | {group['checkpoint']} | "
                     f"{group['games']} | {group['plies']/group['games']:.2f} | "
                     +" | ".join(ratios)+f" | {group['forced']} |")
    if "passes" in notes:
        lines += ["","## Could a second pass secure an immediate win?","",note(notes),"",
                  ("Each game enters one category. None means no winning second pass for the learner. "
                   "Taken and delayed are both observed wins. Draw and loss describe the actual outcomes "
                   "after Qwen declined an immediate win. Replacing only the earliest opportunity ends the "
                   "game without changing any preceding move. The [intervention](../../reviews/10-development-values.md) "
                   "was specified after seeing self-play decisions and before the matches. "
                   f"[Changed games](../../../results/runs/{run}.json) are under `paired.changes`."),"",
                  "| Mode | Weights | Opponent | None | Taken | Delayed | Draw | Loss | Extra points |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in notes["passes"]:
            t = r["counts"]
            lines.append(f"| {MODES[r['mode']]} | {r['checkpoint']} | {r['opponent']} | {t['none']} | "
                         f"{t['taken']} | {t['delayed']} | {t['draw']} | {t['loss']} | "
                         f"{t['loss']+t['draw']/2:g} |")
    return "\n".join(lines)


def figure(row):
    """Use a zero baseline, explicit before/after numbers and signs independent of color."""
    s = Sheet(1440,HEIGHT,CREAM)
    s.rect(0,0,1440,115,INK)
    s.label(42,45,"MATCH POINTS    /    "+row["kind"].upper(),21,MINT,True)
    s.label(42,90,row["id"],35,PAPER,True,820)
    s.label(856,53,"Win 1    /    Draw ½    /    Loss 0",21,MINT,True)
    s.label(856,89,"Percent of available points, both colors",22,PAPER)
    for j,(mode,title) in enumerate(MODES.items()):
        x = 40+690*j
        s.rect(x,137,666,374,PAPER,14)
        s.label(x+23,177,title+" play",26,INK,True)
        stage = row["evaluation"]["scores"][mode]
        a,b = (stage[name]["opponents"] for name in ("start","final"))
        s.label(x+227,176,f"{a[SETTINGS[0]]['n']} games per setting per checkpoint",18,MUTED,width=412)
        for k,label in enumerate(("Start","Final","Gain (pp)")):
            s.label(x+400+90*k,214,label,17,MUTED,True,center=True)
        for i in (0,50,100):
            pos = x+152+1.78*i
            s.label(pos,214,f"{i}%",16,MUTED,center=True)
            s.line(pos,226,pos,493,"#d1dfd7",1.3)
        for i,bot in enumerate(SETTINGS):
            y = 251+43*i
            s.label(x+22,y,LABELS[bot],18,INK,True,123)
            before,after = a[bot]["score"],b[bot]["score"]
            for k,(v,tone) in enumerate(((before,MUTED),(after,GREEN))):
                s.rect(x+152,y-18+12*k,1.78*v,9,tone)
                s.label(x+400+90*k,y,f"{v:.2f}",18,tone,center=True)
            gain = after-before
            s.label(x+580,y,f"{gain:+.2f}",18,RUST if gain<0 else GREEN if gain>0 else INK,True,center=True)
    s.label(44,562,"Black’s first decision on the same opening",29,INK,True)
    s.label(838,559,"A green marker shows the selected point. Pass has no marker.",19,MUTED,width=556)
    for j,d in enumerate(x for x in row["paired"]["moves"] if x["checkpoint"]!="first"):
        x = 52+349*j
        s.label(x+138,607,MODES[d["mode"]]+"   /   "+d["checkpoint"],22,INK,True,center=True)
        board(s,x,625,277,{"board":row["paired"]["board"],"move":d["move"]})
        visits = "" if d["visits"] is None else f"    ·    {d['visits']} visits"
        s.label(x+138,945,d["action"]+visits,23,INK,True,center=True)
        s.label(x+138,976,f"Prior {d['probability']:.1%}   /   Value {d['value']:+.3f}",18,MUTED,center=True)
    s.label(44,1033,"Top bar = start. Bottom bar = final. Gain is in percentage points. The opening is against the tactical bot.",
            21,INK,width=1350)
    return s.raster()
