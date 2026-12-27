"""Display evidence for two self-play moves in the readme, manuscript and experiment log."""
from .visuals import CREAM, GREEN, INK, MINT, MUTED, PAPER, RUST, Sheet, board

TITLE = "How did Qwen choose a move?"
INTRO = ("These are two real self-play decisions by the same post-trained Qwen after its first block of "
         "Go training. Qwen outputs move scores and a position value. It generates no verbal explanation. "
         "We can trace the choice through the recorded probabilities, the exploration noise added during "
         "training, and the moves tried by search. Neither game belongs to the match against the starting player.")


def explain(r,trials):
    """Report what was tried and the exact score of a second pass in the mover's perspective."""
    played,other = r["table"][1],r["table"][-1]
    lead = (f"{r['side']} to move. The network favored {r['prior']}. After exploration noise, "
            f"{r['first']} ranked first. All {trials} search visits went to {r['played']}. ")
    if r["played"]=="pass":
        return lead+f"The opponent had just passed. Passing ended the game and won by {r['actual']} points."
    return (lead+f"Search never tried pass, even though it had {other['prior']:.2%} of the original probability. "
            f"The mean return for {r['played']} was {played['q']:+.3f}. Passing would have won immediately by "
            f"{r['finish']} points. Qwen played {r['played']} and eventually lost by {-r['actual']}. "
            "The continuation shows a missed guaranteed win. It does not show that the played move forced a loss.")


def cells(c):
    """The dash distinguishes an unknown value from an estimated draw."""
    return [c["name"],f"{c['prior']:.2%}",f"{c['mixed']:.2%}",str(c["visits"]),
            "—" if c["q"] is None else f"{c['q']:+.3f}"]


def figure(rows):
    """Use one board and one aligned set of numerical columns for each recorded decision."""
    s = Sheet(1440,864,CREAM)
    s.rect(0,0,1440,110,INK)
    s.label(42,40,"QWEN   /   SELF-PLAY AFTER THE FIRST TRAINING BLOCK",21,MINT,True)
    s.label(42,85,"One chance to win by passing. Two different decisions.",35,PAPER,True)
    for i,r in enumerate(rows):
        y = 132+346*i
        color = GREEN if not i else RUST
        s.rect(28,y,1384,328,PAPER,16)
        board(s,47,y+12,298,r)
        s.label(385,y+48,"WIN FOUND" if not i else "WIN MISSED",23,color,True)
        s.label(651,y+48,f"{r['side']}   /   move {r['ply']}   /   Qwen value {r['value']:+.3f}",22,MUTED)
        s.rect(379,y+71,993,41,INK,7)
        xs = (404,554,751,1044,1190)
        for x,t in zip(xs,("Move","Network","After noise","Visits","Mean return"),strict=True):
            s.label(x,y+100,t,21,CREAM,True)
        for j,c in enumerate(r["table"]):
            dy = y+120+j*43
            if c["name"]==r["played"]:
                s.rect(379,dy-3,993,41,"#dff5eb" if not i else "#fee8dc",6)
            for x,t in zip(xs,cells(c),strict=True):
                s.label(x,dy+26,t,23,INK,c["name"]==r["played"])
        msg = (f"Black passed and won by {r['actual']}." if not i else
               f"White played {r['played']} and lost by {-r['actual']}. Passing would have won by {r['finish']}.")
        s.label(385,y+299,msg,28,color,True,985)
    s.label(42,850,"Shaded row = played move    /    — = never visited    /    Only selected legal moves shown",
            22,INK,True)
    return s.raster()


def short(d):
    """Keep the original prompt in the linked table and the key explanation next to the figure."""
    return "\n\n".join(f"**{label}.** "+explain(r,d["trials"])
                        for label,r in zip(("Win found","Win missed"),d["rows"],strict=True))


def write(d,folder):
    """Expose the exact inputs, decoder outputs used by search and hook for independent replay."""
    from .reports import save

    lines = ["# "+TITLE,"",INTRO,"",
             "![Both positions and selected move statistics](../../../docs/assets/decisions.png)","",
             ("[Evidence and move histories](../../../results/checks/decisions.json) · "
              "[Reproduce](../../../docs/audit.md#decisions) · [Selection and limits](../../reviews/22-decisions.md)"),
             "",("Network is the initial policy over legal moves. After noise is the root prior used during self-play. "
                 "The mean return is the average result backed up from visited continuations for the current player. "
                 "It can include model estimates. A terminal result comes from the referee. A dash means unvisited. "
                 "Values run from −1 for loss to +1 for win, with 0 for draw. X is Black, O is White and P0 is a pass.")]
    for r in d["rows"]:
        lines += ["",f"## {r['side']} at move {r['ply']}","",explain(r,d["trials"]),"",
                  (f"Game `{r['id']}`. Initially {r['legal']} legal moves and value {r['value']:+.6f}. "
                  "Table rows cover the initial favorite, the move played, and pass."),"",
                  "```text",r["prompt"].rstrip(),"```","",
                  "| Move | Network | After noise | Visits | Mean return |","|---|---:|---:|---:|---:|"]
        lines.extend("| "+" | ".join(cells(c))+" |" for c in r["table"])
        lines += ["","Recorded continuation from this decision — "+" ".join(r["continuation"])+"."]
    save(folder/"decisions.md","\n".join(lines))


def manuscript(p,d,assets):
    """The phase and data provenance matter because play in a match omits the added noise."""
    p.page("Appendix   /   Decisions in self-play")
    p.head(TITLE)
    p.p(INTRO+" [20]",9.6)
    p.figure(assets/"decisions.png",864/1440)
    p.p("The shaded move was played. A dash means search supplied no estimate. Returns are signed "
        "for the mover. A second pass terminates the game, so the alternative score is exact [20][30].",
        9,color=MUTED)
    for r in d["rows"]:
        p.p(explain(r,d["trials"]),9.6)
    p.p("Examples were selected after observing outcomes. We show the first eligible case in each category "
        "in the first block played after updating the network. These cases illustrate choices, not frequencies.",9)
