"""Show learning, actual played moves and independent match results on separate figures.

OpenSpiel's AlphaZero plots separate policy and value losses from evaluation returns.
https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/alpha_zero/analysis.py#L204-L241
We retain every optimizer update without subsampling or smoothing.
"""
from .az_report import identity, link
from .diagnostics import chart
from .verbal import DIGIT_RUN, NAME, TERMINAL_RUN
from .visuals import CREAM, GREEN, INK, MINT, MUTED, OCHRE, PAPER, RUST, Sheet, board

LABELS = {"primary":"Final vs start","repeat":"Reserved openings",
          "uniform-start":"Start vs uniform","uniform-final":"Final vs uniform"}
OUTCOMES = {1:"Win",0:"Draw",-1:"Loss"}


def title(r):
    return {NAME:"Token probabilities",TERMINAL_RUN:"Terminal replay",DIGIT_RUN:"Written scores"}[identity(r)]


def training(r):
    """Reuse the original four-panel plot with replay draws separate from newly visited roots."""
    t = r["training"]
    blocks = [dict(b,mean_visited=b["distinct"]) for b in r["observed"]["blocks"]]
    if ([x["step"] for x in t["metrics"]]!=list(range(1,t["updates"]+1))
            or [b["block"] for b in blocks]!=list(range(1,len(blocks)+1))
            or sum(b["examples"] for b in blocks)!=t["examples"]
            or any(not -1<=b["mean_reward"]<=1 for b in blocks)):
        raise ValueError("Inconsistent language trajectory")
    return {"id":identity(r),"kind":title(r),"metrics":t["metrics"],"updates":t["updates"],
            "blocks":blocks,"games":sum(b["games"] for b in blocks)}


def selected(r):
    """Use one occupied board per available outcome, always in win, draw, loss order."""
    rows = r["observed"]["examples"]
    return [rows[str(v)] for v in OUTCOMES if str(v) in rows]


def positions(r,*,starting=False):
    """Draw the pre-action board. A ring shows the move selected by search, unless it passed."""
    s = Sheet(1440,722,CREAM)
    s.rect(0,0,1440,98,INK)
    s.label(42,43,"SELF-PLAY    /    "+title(r).upper(),19,MINT,True)
    s.label(42,79,"What Qwen preferred and what search played",30,PAPER,True)
    examples = selected(r)
    for i,x in enumerate(examples):
        left = (1440-452*len(examples))/2+i*452
        center = left+217
        s.rect(left,120,434,531,PAPER,14)
        side = "Black" if x["turn"]==1 else "White"
        s.label(center,160,f"{OUTCOMES[x['reward']]} for {side}   ·   Turn {x['ply']}",25,INK,True,400,True)
        board(s,center-165,179,330,x)
        s.label(center,549,f"Favorite  {x['favorite']}      Value  {x['value']:+.3f}",22,MUTED,center=True)
        a = x["move"]
        s.label(center,586,f"Played  {x['action']}   ·   {x['visits'][a]} / {sum(x['visits'])} visits",25,GREEN,True,390,True)
        s.label(center,621,f"Prior on this move   {x['policy'][a]:.2%}",20,INK,center=True)
    stage = "first" if starting else "last"
    s.label(720,695,f"First occupied board per mover result in the {stage} block. The outcome cannot grade the explanation.",
            22,INK,True,1360,True)
    return s.raster()


def panel_scores(r):
    """Only show a reserve when it was actually played. Preserve the order in the protocol."""
    panels = r["evaluation"]["panels"]
    for key,label in LABELS.items():
        if key in panels:
            score = panels[key]["scores"]
            lo,hi = score["interval"]
            n = score["games"]
            if (n<=0 or n!=score["wins"]+score["draws"]+score["losses"]
                    or score["points"]!=score["wins"]+.5*score["draws"] or not 0<=lo<=hi<=1):
                raise ValueError("Invalid match score or interval")
            yield label,score


def results(r):
    """Show points on a common zero to one scale. The advancement criterion uses outright wins."""
    s = Sheet(1440,642,CREAM)
    s.rect(0,0,1440,109,INK)
    s.label(45,43,"PAIRED GAMES    /    "+title(r).upper(),19,MINT,True)
    s.label(45,85,"Does the trained player beat its starting checkpoint?",32,PAPER,True)
    s.label(48,158,"Player and opponent",21,MUTED,True)
    s.label(390,158,"W / D / L",21,MUTED,True)
    s.label(1200,158,"Points per game",21,MUTED,True)
    for j in range(5):
        x = 628+130*j
        s.line(x,176,x,494,"#d5e0dc" if j!=2 else OCHRE,2.5)
        s.label(x,158,f"{j/4:.0%}",20,MUTED,center=True)
    for i,(label,v) in enumerate(panel_scores(r)):
        y = 221+i*78
        s.label(48,y,label,25,INK,True,330)
        counts = " / ".join(str(v[k]) for k in ("wins","draws","losses"))
        s.label(390,y,counts,24,INK,width=198)
        point = v["points"]/v["games"]
        lo,hi = v["interval"]
        x1,x2 = 628+520*lo,628+520*hi
        color = GREEN if label.startswith(("Final","Reserved")) else RUST
        s.line(x1,y-7,x2,y-7,color,5)
        for end in (x1,x2):
            s.line(end,y-17,end,y+3,color,3)
        s.dot(628+520*point,y-7,9,color)
        s.label(1200,y,f"{point:.2%}",26,color,True)
        s.label(1200,y+26,f"[{lo:.1%}, {hi:.1%}]",18,MUTED)
    s.label(48,554,"Whiskers show the 95% bootstrap interval across paired openings. A draw earns half a point.",
            23,INK,True,1330)
    s.label(48,599,"Advancement requires winning more than half of all games. Each panel represents one training seed.",
            21,MUTED,width=1330)
    return s.raster()


def shared_inputs(r):
    """Equal axes, fixed limits and an identity line for each of the two readouts."""
    d = r["selfplay_comparison"]["shared"]
    s = Sheet(1440,810,CREAM)
    s.rect(0,0,1440,116,INK)
    s.label(42,43,"SELF-PLAY    /    "+title(r).upper(),19,MINT,True)
    s.label(42,89,f"What changed on the same {d['count']:,} inputs?",37,PAPER,True)
    for i,heading in enumerate(("Probability of passing","Value for the mover")):
        x = 175+700*i
        origin,width = 212,415
        s.label(x+width/2,170,heading,29,INK,True,center=True)
        s.rect(x,origin,width,width,PAPER)
        for k in range(5):
            n = k/4
            label = f"{2*n-1:g}" if i else f"{n:.0%}"
            s.line(x+width*n,origin,x+width*n,origin+width,"#c7d7d2")
            s.line(x,origin+width*(1-n),x+width,origin+width*(1-n),"#c7d7d2")
            s.label(x-47,origin+width*(1-n)+8,label,19,MUTED,center=True)
            s.label(x+width*n,origin+width+33,label,19,MUTED,center=True)
        s.label(x-50,origin-25,"After",18,INK,True,center=True)
        s.label(x+width/2,697,"At initialization",21,INK,True,center=True)
        s.line(x,origin+width,x+width,origin,INK,2)
        for point in d["points"]:
            a,b = point[2*i:2*i+2]
            if i:
                a,b = (a+1)/2,(b+1)/2
            s.dot(x+width*a,origin+width*(1-b),6,GREEN if b<a else RUST if b>a else INK)
    s.label(44,750,"Vertical axis shows the actor after the first block. Below the line means the prediction fell.",
            24,INK,True,1340)
    s.label(44,788,"Each point represents one shared prompt and legal set. Points can overlap. A decrease need not improve play.",
            21,MUTED,width=1340)
    return s.raster()


def input_page(p,r,assets):
    from .az_compare import GUIDE, notes, pass_rows, sensitivity

    p.page("Shared positions   /   "+title(r))
    p.head("Comparing the same inputs",16)
    p.figure(assets/f"shared-{identity(r)}.png",810/1440)
    for line in notes(r):
        p.p(line,9)
    p.p(sensitivity(r["selfplay_comparison"]["shared"]),9)
    p.head("Second passes in self-play",14)
    p.table(["Block","Win","Won","Loss","Prior","Visits","Lost","Draw","Forced"],pass_rows(r),[1/9]*9,16,8.2)
    p.p(GUIDE,9)
    source(p,r)


def images(r):
    """The same names are used by the paper, web report, project page and experiment record."""
    run = identity(r)
    names = {f"training-{run}.png":chart}
    if r.get("selfplay_comparison"):
        names[f"shared-{run}.png"] = shared_inputs
    if selected(r):
        names[f"examples-{run}.png"] = positions
    if r.get("evaluation"):
        names[f"match-{run}.png"] = results
    return names


def save(r,folder):
    for name,draw in images(r).items():
        draw(training(r) if draw is chart else r).save(folder/name)


def source(p,r):
    """Make the run-specific evidence reachable in one click, without a fragile page number."""
    p.y += 15
    p.text(p.left,p.y,"Open complete prompts, generated text, raw games and verification results",9,"Bold",GREEN)
    y = p.height-p.y
    p.c.linkURL(link(identity(r)),(p.left,y-3,p.left+p.w,y+10),relative=0,thickness=0)
    p.y += 10


def first_pages(p,r,assets,*,complete):
    """Retain the actual starting choices when later training curves replace the partial figure."""
    run = identity(r)
    if not complete:
        p.page("Language results   /   First block")
        p.head(title(r)+" before the next self-play block",15)
        p.p(r["summary"],9.3)
        p.figure(assets/f"training-{run}.png",850/1440)
        p.p(r["timing"],9)
        p.p("The top panels show each optimizer step. Each point in the bottom panels summarizes a whole "
            "block. Rewards average sampled final results for the player to move, including repeats. "
            "The other panel counts distinct visited moves per root. Match evaluation is pending.",9)
        source(p,r)
    if r["case"]:
        p.page("Self-play   /   Starting player")
        p.head("When an explanation recommends an occupied point",15)
        p.p(r["case"],9.4)
        p.figure(assets/f"first-{run}.png",722/1440)
        for x in selected(r):
            side = "Black" if x["turn"]==1 else "White"
            p.head(f"{side} on turn {x['ply']}   /   full answer before search",11)
            p.p(x["reason"].strip(),8.7,literal=True)
        p.p("The ring marks the move actually played. We kept the first occupied position for each "
            "mover outcome, then inspected those answers. This case does not estimate an error rate.",9)
        source(p,r)


def match_checks(p,r):
    """Report within-game decisions and paired text interventions after all matches finish."""
    from .az_passes import details, display

    ev = r["evaluation"]
    d = display(ev["panels"])
    p.page("Evaluation checks   /   "+title(r))
    p.head("When did each player pass?",16)
    p.table(["Player","Pass/choice","Expected","Behind","Capture","Lost","Won/available","Forced"],
            d["rows"],[.205,.133,.122,.083,.101,.079,.161,.116],17,7.7)
    p.p(d["note"],9.3)
    p.p("The primary comparison uses both colors on each opening. Each export faces the uniform bot "
        "on a separate shared opening set. Counts on the two players’ turns can differ. The margins "
        "include komi. Passing while behind only fixes the result after the opponent has just passed.",9.3)
    p.p(details(ev["panels"]),9.1)
    p.head("Does changing the explanation affect the readout?",14)
    p.p("Keep each primary opening, Black to move, its legal moves and the weights fixed. Substitute "
        "the explanation for the next opening of the same length, wrapping within that length. "
        "Measure both outputs again before search. Total variation equals half the sum of absolute "
        "differences in move probabilities. Value shifts use the signed reward scale. New text and "
        "new tokens count pairs with different visible text or token sequences, ignoring end markers.",9.3)
    p.table(["Export","Positions","New text","New tokens","Top changed","Mean TV","Mean abs. shift"],
            [(k,s["positions"],s["changed_text"],s["changed_tokens"],s["changed_top"],f"{s['mean_tv']:.5f}",
              f"{s['mean_absolute_value_change']:.5f}") for k,s in ev["reason_effect"].items()],
            [.11,.13,.12,.15,.16,.125,.205],18,8.0)
    d = ev["difference"]
    lo,hi = d["interval"]
    p.p(f"Change in point rate against uniform, final minus start, {100*d['change']:+.2f} percentage "
        f"points. The paired opening bootstrap interval is [{100*lo:+.2f}, {100*hi:+.2f}]. "
        "Pass counts are exploratory. Swapping the text can change the input length, topic and "
        "board references. Sensitivity alone cannot establish that the text helps play or is accurate.",9.3)
    source(p,r)


def pages(p,r,assets):
    """Each training trajectory has its own page, followed by its comparisons after evaluation."""
    from .az_report import note

    run = identity(r)
    p.page("Language results   /   "+title(r))
    p.head("Self-play with "+title(r).lower(),16)
    p.p(note(r),9.2)
    p.figure(assets/f"training-{run}.png",850/1440)
    p.p("The top row shows every AdamW update. Reward is the mean signed result for sampled movers, "
        "including repetitions. The distinct move count averages all new roots per block. Games, "
        "inputs and targets change between blocks. Neither loss measures independent strength.",9)
    rows = r["observed"]["blocks"]
    p.table(["Block","Games","Turns","Replay draws","Unique draws","Passes","Longest reply"],
            [(b["block"],b["games"],b["positions"],b["examples"],b["distinct_examples"],b["passes"],
              f"{b['longest']:,} tokens") for b in rows],[.085,.095,.105,.19,.175,.125,.225],17,8)
    p.p("Counts of unique draws refer to game and turn IDs. Length excludes the end token. The next "
        "table compares errors on the same self-play turns. The reference forecast is always zero. "
        "Later actor decisions affect the outcome. These are exploratory comparisons [34].",9)
    p.table(["Block","Mean value","Favors mover","Opposite signs","Value MSE","Search MSE","Zero MSE"],
            [(b["block"],f"{b['root_value']:+.3f}",f"{b['favored']:.1%}",f"{b['opposite']:.1%}",
              *(f"{b[k]:.3f}" for k in ("network_error","search_error","zero_error"))) for b in rows],
            [.08,.14,.155,.19,.14,.15,.145],17,8)
    p.p("Opposite signs measures disagreement between the network value and the visit-weighted search "
        "return. Each played turn has equal weight. Longer games contribute more turns. Both mean squared "
        "errors (MSE) use the signed outcome from the current player’s perspective.",9)
    source(p,r)
    if r.get("selfplay_comparison"):
        input_page(p,r,assets)
    if not selected(r) and not r.get("evaluation"):
        return
    p.page("Language results   /   "+title(r))
    if selected(r):
        p.head("Choices in the last self-play block",15)
        p.figure(assets/f"examples-{run}.png",722/1440)
        p.p("The ring marks a placement. A pass has no ring. The generating actor has completed only the "
            "preceding updates. The final adapter is tested separately after the last block.",9.1)
    if r.get("evaluation"):
        p.head("Paired comparisons under search",14)
        p.figure(assets/f"match-{run}.png",642/1440)
        p.table(["Match","Wins","Draws","Losses","Point rate","95% interval"],
                [(label,v["wins"],v["draws"],v["losses"],f"{v['points']/v['games']:.2%}",
                  " to ".join(f"{z:.1%}" for z in v["interval"])) for label,v in panel_scores(r)],
                [.25,.1,.11,.11,.16,.27],15,8.1)
        p.p("Resample whole opening pairs within depth. These intervals describe variation over the sampled "
            "openings for one trajectory. They omit uncertainty over training seeds. The uniform opponent "
            "chooses from all legal moves including pass [34][48].",9)
    source(p,r)
    if r.get("evaluation"):
        match_checks(p,r)
