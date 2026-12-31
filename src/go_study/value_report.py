"""Describe the pilot actor at collection time. These observations are separate from match scores."""
import math
from collections import Counter

from .registry import DESIGN
from .root_visits import DEPTH
from .value_check import PILOT

KINDS = ("win","draw","loss")


def check(d,record=None):
    """Keep denominators, drawing rates and any frozen game identities consistent."""
    rows = d["blocks"]
    if (d["run_id"]!=PILOT.run_id or d["trials"]!=DESIGN["search"]["simulations"]
            or d["opening_plies"]!=DEPTH or not 1<=len(rows)<=DESIGN["training"]["blocks"]):
        raise ValueError("Wrong pilot value comparison")
    if record and len(record["blocks"])!=len(rows):
        raise ValueError("Refresh the comparison after the final pilot block")
    for n,r in enumerate(rows,1):
        p = r["passes"]
        g = r["games"]
        if (r["block"]!=n or g!=r["black"]+r["draws"]+r["white"] or g<1
                or not 2*g<=r["opening_positions"]<=min(r["positions"],DEPTH*g)
                or r["zero"]!=1-r["draws"]/g
                or r["color"]!=r["zero"]-((r["black"]-r["white"])/g)**2
                or not all(0<=v<=4 for key in ("opening","all") for v in r[key].values())
                or sum(p["first"].values())!=g or p["draw"]["played"]!=r["draws"]
                or sum(p[k]["played"] for k in KINDS)!=g
                or not all(0<=p[k]["forced"]<=p[k]["played"]<=p[k]["visited"]<=p[k]["opportunities"]
                           for k in KINDS)):
            raise ValueError("Inconsistent pilot values or pass counts")
        if record:
            original = record["blocks"][n-1]
            if (r["sha256"]!=original["raw_sha256"] or any(
                    r[k]!=original[k] for k in ("games","positions","black","white","draws","two_pass_games"))):
                raise ValueError("Pilot blocks differ from the frozen games")


def totals(d):
    """Opportunity counts and the first intervention per game have separate denominators."""
    rows = d["blocks"]
    sections = {k:sum((Counter(r["passes"][k]) for r in rows),Counter()) for k in (*KINDS,"first")}
    return {**sections,"games":sum(r["games"] for r in rows),"positions":sum(r["positions"] for r in rows)}


def note(d):
    """A compact comparison for the README, manuscript and progress reports."""
    t,rows = totals(d),d["blocks"]
    w,f = t["win"],t["first"]
    lower,opening = (sum(r[k]["search"]<r[k]["network"] for r in rows) for k in ("all","opening"))
    return (f"The search estimate includes the root prediction once. Averaging squared error within games, "
            f"then across games, it fit self-play outcomes better than the network alone "
            f"in {lower} of {len(rows)} blocks over full games and {opening} of {len(rows)} in the opening. "
            f"A second pass would have won immediately in "
            f"{w['opportunities']:,} positions. Search visited pass in {w['visited']:,} and the player "
            f"chose it in {w['played']:,}. Taking the first winning second pass for either side would have "
            f"changed {f['draw']+f['loss']:,} of {t['games']:,} results. The player with that opportunity "
            f"later drew {f['draw']:,} games and lost {f['loss']:,}. This replay measures decisions in "
            "the recorded games. Playing strength requires separate matches.")


def pending(d):
    """Describe only the verified blocks until a complete training release becomes available."""
    n = len(d["blocks"])
    text = f"""# {d['run_id']} · Development pilot

The [interim analysis](values.md) covers {n} saved blocks of search-guided self-play with post-trained Qwen and LoRA. This is a development seed. It contributes no study runs. The full training and paired match records are pending.

[Status and resource samples](../../progress.md) · [Settings and run order](../../runs.md) · [Model and reward](../../preregistration.md#learning-and-search) · [Learning notes](learnings.md)
"""
    lessons = f"""# What the saved games show

{note(d)}

[Errors, positions and denominators](values.md) · [Restart and numerical limits](../../reviews/08-recovery.md) · [Exploratory analysis plan](../../reviews/10-development-values.md)

A search can assign the right reward to a winning terminal edge and still fail to try it. To measure that distinction, check both the number of winning passes available and the number visited. To test playing strength independently, the pilot must still face the paired development opponents.
"""
    return text,lessons


def report(d):
    """Provide every block, with raw denominators, including short games and unforced losses."""
    t = totals(d)
    lines = ["# Could the player anticipate a win?","",note(d),"",
             ("[Method and timeline](../../reviews/10-development-values.md) · "
             "[Block records](../../../results/checks/pilot-values.json) · "
             "[Verify after release](../../../docs/audit.md#outcome-predictions-and-second-passes)"),"",
             "## Predicting the result before each move","",
             ("The network predicts a signed outcome. Search averages it with the outcomes backed up from "
             "its simulations. We square the gap to the actual signed result, average within each game, "
             "then average equally across games. Smaller errors are better. The two references always "
             "predict zero or use the best constant for Black with its sign reversed for White. The latter "
             "knows all results in the block. The same references apply to both sets of moves."),"",
             "![Mean squared error on all moves and the opening subset](../../../docs/assets/values.png)","",
             ("| Block | Games | Black wins | White wins | Draws | Two moves | Moves | Opening moves | "
             "Zero | Color in hindsight | Network | Search | Opening network | Opening search |"),
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in d["blocks"]:
        counts = [b[k] for k in ("block","games","black","white","draws","two_pass_games",
                                    "positions","opening_positions")]
        errs = [b["zero"],b["color"],*[b[group][k] for group in ("all","opening") for k in ("network","search")]]
        lines.append("| "+" | ".join([*(f"{v:,}" for v in counts),*(f"{v:.6f}" for v in errs)])+" |")
    lines += ["",(f"Opening means the first {d['opening_plies']} moves or the whole game if shorter. "
              f"The table covers {t['positions']:,} moves before sampling for training. A higher draw rate "
              "improves the zero reference automatically. Positions and playing policies change between blocks. "
              "A reduction in these errors alone cannot demonstrate learning."),"",
              "## What would a second pass do?","",
              ("A pass immediately after another pass ends the game. Counts below are decisions for the "
              "player to move. Each cell gives **opportunities / visited by search / played / forced**. "
              "The opportunities include unvisited legal passes. Every visited terminal pass returned "
              "the signed outcome for its mover. The distinct board count uses exact stone locations "
              "within each block and includes drawn games only."),"",
              "| Block | Winning pass | Drawing pass | Losing pass | Distinct drawn boards |",
              "|---:|---:|---:|---:|---:|"]
    for b in d["blocks"]:
        p = b["passes"]
        cells = [" / ".join(str(p[k][m]) for m in ("opportunities","visited","played","forced")) for k in KINDS]
        lines.append(f"| {b['block']} | "+" | ".join(cells)+f" | {p['distinct_draw_boards']} |")
    lines += ["","## Count each game once","",
              ("At the first opportunity for either color to win by ending play, replace the actual "
              "choice with pass. The game ends there. Each column describes the real continuation for "
              "that player. Only the last two columns change who won. A delayed win is still a win."),"",
              "| Block | No such choice | Took win | Won later | Drew instead | Lost instead |",
              "|---:|---:|---:|---:|---:|---:|"]
    for b in d["blocks"]:
        f = b["passes"]["first"]
        lines.append(f"| {b['block']} | {f['none']} | {f['taken']} | {f['delayed']} | {f['draw']} | {f['loss']} |")
    lines += ["",("This exploratory rule applies to the saved prefix only. The result of alternative play "
              "after declining a drawn or losing pass is unknown. The [registered player](../../preregistration.md) "
              "does not have this intervention. [Explore each block](https://burnycoder.github.io/"
              "selfplay-reinforcement-learning-llm-go/#valueReplay).")]
    ex = next((b["passes"]["example"] for b in d["blocks"] if b["passes"]["example"]),None)
    if ex:
        lines += ["","## First missed winning pass in order","",
                  (f"Game `{ex['id']}`, move {ex['ply']}. X is Black, O is White. The top row is north. "
                  "The model input ends with a move request."),"","```text",ex["prompt"].rstrip(),"```","",
                  (f"The player chose **{ex['actual']}** with {ex['actual_visits']} visits. Pass had "
                  f"{ex['pass_visits']} visits and a network probability of {ex['pass_prior']:.3%} "
                  f"before exploration noise. Passing would have ended at Black minus White "
                  f"{ex['pass_margin']:+d} after komi. The actual final margin was {ex['margin']:+d}. "
                  "A guaranteed win is one correct action. It need not be the only winning move.")]
    return "\n".join(lines)


def figure(d):
    """Use a common origin, scale and block order. The table retains overlapping values."""
    from .visuals import CREAM, GREEN, INK, MINT, MUTED, PAPER, RUST, Sheet

    rows = d["blocks"]
    s = Sheet(1440,615,CREAM)
    s.rect(0,0,1440,100,INK)
    s.label(42,40,"DEVELOPMENT    /    OUTCOME PREDICTION",20,MINT,True)
    s.label(42,80,"How close was each estimate to the actual game result?",31,PAPER,True)
    s.label(1180,63,"Lower is better",24,MINT,True)
    styles = [("zero","Always zero","#6f7878",8),("color","Color in hindsight","#9c69ae",6),
              ("network","Qwen",RUST,5),("search","After search",GREEN,4)]
    for x,(_,title,color,r) in zip((60,365,820,1100),styles,strict=True):
        s.line(x,141,x+48,141,color,3)
        s.dot(x+24,141,r,color)
        s.label(x+66,149,title,23,INK,True)
    maximum = max(max(b["zero"],*b["all"].values(),*b["opening"].values()) for b in rows)
    top = max(.25,math.ceil(maximum*4)/4)
    for x,group,title in ((38,"all","All moves"),(730,"opening",f"First {DEPTH} moves per game, at most")):
        s.rect(x,176,670,360,PAPER,16)
        s.label(x+28,217,title,23,INK,True)
        s.label(x+590,217,"MSE",21,MUTED,True)
        left,right,bottom = x+86,x+639,455
        for i in range(5):
            y = bottom-48*i
            s.line(left,y,right,y,"#dbe5e1",1.5)
            s.label(x+42,y+6,f"{top*i/4:.3f}".rstrip("0").rstrip("."),18,MUTED,center=True)
        for j,b in enumerate(rows):
            px = left+(right-left)*(j/(len(rows)-1) if len(rows)>1 else .5)
            s.label(px,bottom+30,str(b["block"]),17,MUTED,center=True)
        s.label(x+359,518,"Self-play block",19,INK,center=True)
        for k,_,color,r in styles:
            previous = None
            for j,b in enumerate(rows):
                v = b[k] if k in b else b[group][k]
                point = (left+(right-left)*(j/(len(rows)-1) if len(rows)>1 else .5),bottom-192*v/top)
                if previous:
                    s.line(*previous,*point,color,2 if k in b else 3.6)
                s.dot(*point,r,color)
                previous = point
    s.label(45,573,"Mean squared error (MSE) gives each game equal weight. Each block uses its own games.",
            22,INK,True)
    s.label(45,601,"The color reference knows the outcomes. Predictions use the weights before learning from that block.",
            20,MUTED,width=1330)
    return s.raster()
