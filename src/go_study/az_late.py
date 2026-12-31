"""Three post hoc decisions after a pass. Replay the search and score only the immediate alternative."""
from .az_first import path
from .go import KOMI, coordinate, replay, verify_replay
from .records import read_json
from .registry import RESULTS, stable_seed
from .verbal import CFG, NAME

PATH = RESULTS/"checks"/"language-late-passes.json"


def reconcile(data,games):
    """Check every illustrated history and root against the complete released block."""
    pending = {item["game"]:item for item in data["cases"]}
    for game in games:
        if item:=pending.pop(game["id"],None):
            n = len(item["moves"])
            if game["moves"][:n]!=item["moves"] or game["decisions"][n-1]!=item["decision"]:
                raise ValueError("A published second-pass decision changed")
    if pending:
        raise ValueError("Missing second-pass example")


def decision(item,spec,codec):
    """Separate Qwen's move probabilities, the perturbed search prior and the actual visit order."""
    from .az_model import verify_decision
    from .az_reference import Answers, reconstruct
    from .rollout import game_id

    history = item["moves"]
    index,n = item["index"],len(history)
    if (item["game"]!=game_id(spec.job,2,index) or n<=CFG["sampling_moves"]
            or history[-2]!=spec.size**2):
        raise ValueError("Expected a second-pass opportunity after move sampling")
    s = replay(spec.size,history[:-1])
    d,move = item["decision"],history[-1]
    verify_decision(codec,s,d,move,spec.trials)
    seed = stable_seed(spec.job.seed,spec.job.start,"self-play",2,index,n-1)
    answers = Answers(codec,item["answers"])
    trace = {}
    reconstruct(s,d,move,seed,True,spec.trials,answers,trace=trace)
    answers.done()
    # A pass ends the game at this exact score. No inference about the unplayed continuation.
    a = s.pass_move
    margin = s.turn*verify_replay(spec.size,[*s.moves,a])
    if not s.play(a).done or margin!=s.turn*s.margin or d["visits"][move]!=max(d["visits"]):
        raise ValueError("Recheck scoring and action selection")

    def choice(i):
        return {"raw":d["policy"][i],"mixed":trace["prior"][i],"visits":d["visits"][i]}

    q = d["q"][a] if d["visits"][a] else None
    if q is not None and q!=s.turn*s.play(a).winner:
        raise ValueError("Incorrect signed backup on terminal pass")
    # If the played move was pass, use the first explored placement as the comparator.
    from .az_passes import limit

    other = [i for i in d["legal"] if i!=a and d["visits"][i]]
    point = move if move!=a else next(i for i in trace["sequence"] if i!=a)
    return {"id":item["game"],"ply":n,"board":list(s.rows),"actor":"Black" if s.turn==1 else "White",
            "compared":choice(point),"placement":coordinate(spec.size,point),
            "bound":limit(trace["prior"][a],spec.trials) if margin<0 and len(d["legal"])>=spec.trials else None,
            "other":len(other),"placements":len(d["legal"])-1,"most_other":max(d["visits"][i] for i in other),
            "min_other":min(d["q"][i] for i in other),"max_other":max(d["q"][i] for i in other),
            "margin":margin,"status":("Pass would lose" if margin<0 else "Pass would win") if move!=a else "Lost by passing",
            "played":choice(move),"passed":choice(a),"action":coordinate(spec.size,move),"move":move,
            "q":q,"value":d["value"],"sequence":[coordinate(spec.size,x) for x in trace["sequence"]],
            "answer":d["text"]["reason"],"prompt":d["text"]["prompt"],"tokens":len(d["text"]["tokens"])-1}


def surface(data):
    """Link the real searches to the same frozen actor and check the quoted errors."""
    from .az_model import codec_for, specification

    first = read_json(path(NAME))
    if (data["run"]!=NAME or data["actor"]!=first["exports"]["first"]
            or data["updates"]!=first["training"]["updates"]):
        raise ValueError("Wrong block or adapter")
    spec,codec = specification(),codec_for(NAME)
    a,b,c = [decision(item,spec,codec) for item in data["cases"]]
    if (a["margin"]>=0 or a["q"]!=-1 or b["margin"]<=0 or b["q"] is not None
            or "three-in-a-line pass" not in a["answer"] or "extra points per pass" not in b["answer"]):
        raise ValueError("Recheck the outcome and the factual checks")
    a["issue"] = "The proposed third consecutive pass is impossible. A second pass ends the game."
    b["issue"] = (f"Passing awards no points. White gets {KOMI[spec.size]:g} points of komi once, "
                  "regardless of how often either player passes.")
    if (c["move"]!=spec.size**2 or c["q"]!=-1 or c["bound"]!=c["passed"]["visits"]
            or c["most_other"]!=1 or not -1<c["min_other"]<c["max_other"]<0 or "a short pass" not in c["answer"]):
        raise ValueError("Check the measured case of a loss by pass")
    c["issue"] = ("The answer describes a placement as a short pass. Passing places no stone. "
                  "The search recognized the loss on every visit to pass.")
    for row in (a,b):
        action = row["action"]
        row["description"] = (f"{row['actor']} on move {row['ply']} played {action}. A pass would have "
                              f"{'lost' if row['margin']<0 else 'won'} by {abs(row['margin']):g} points.")
    c["description"] = (f"{c['actor']} on move {c['ply']} passed and lost by {abs(c['margin']):g} "
                        f"{'point' if c['margin']==-1 else 'points'}.")
    c["mechanism"] = (f"Pass received {c['bound']} visits, the upper bound here. Of {c['placements']} legal placements, "
                      f"{c['other']} were tried once each. Their estimated returns ranged from {c['min_other']:+.3f} "
                      f"to {c['max_other']:+.3f}, all above the known loss of {c['q']:+g}. Pass had the most visits. "
                      f"{c['placement']} was the first placement tried.")
    return {"cases":[a,b,c],"updates":data["updates"],"trials":spec.trials,
            "summary":(f"After {data['updates']} AdamW updates, both players used the same Qwen weights. "
                       f"{a['description']} {b['description']} {c['description']} These examples were selected after inspection. "
                       "The comparisons give the immediate result of passing. They do not predict who wins if play continues."),
            "method":(f"Self-play mixed {CFG['noise_fraction']:.0%} Dirichlet noise into the probabilities "
                      f"before search. After move {CFG['sampling_moves']}, the most visited move was played. "
                      "Evaluation adds no noise.")}

def markdown(data,full=False):
    """Distinguish a sequence of root traversals from a sequence of moves played in a game."""
    from .az_report import GIT, verbatim

    base = GIT+"/blob/main/"
    lines = ["### When search overruled Qwen and when it missed a win",data["summary"],data["method"],
             (f"[Explore all three boards](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#latePasses) · "
             f"[Raw positions and predictions]({base}results/checks/{PATH.name}) · "
             f"[Checks and limitations]({base}reports/reviews/54-late-passes.md)")]
    for row in data["cases"]:
        played,passed = row["compared"],row["passed"]
        action = row["placement"]
        lines.append(f"**{row['status']}.** {row['description']} The probability of pass went from "
                     f"{passed['raw']:.2%} to {passed['mixed']:.2%} after noise. For {action} it went from "
                     f"{played['raw']:.3%} to {played['mixed']:.2%}. Pass received {passed['visits']} visits "
                     f"and {action} received {played['visits']}. {row['issue']}")
        if row.get("mechanism"):
            lines.append(row["mechanism"])
        title = f"{row['actor']} · {row['tokens']} tokens · Qwen’s explanation before search"
        text = ("<pre>"+verbatim(row["prompt"])+"</pre>\n" if full else "")
        text += "<pre>"+verbatim(row["answer"])+"</pre>"
        text += "\n\nRoot move tried on each simulation, in order · "+", ".join(row["sequence"])+"."
        lines.append(f"**{title}**\n\n{text}" if full else f"<details><summary>{title}</summary>\n\n{text}\n</details>")
    return "\n\n".join(lines)


def figure(data):
    """Compare selected opportunities. Each square is one visit to a move at the root."""
    from .visuals import CREAM, GREEN, INK, MINT, MUTED, OCHRE, PAPER, RUST, Sheet, board

    s = Sheet(1440,1039,CREAM)
    s.rect(0,0,1440,104,INK)
    s.label(42,40,f"QWEN   /   SELF-PLAY AFTER {data['updates']} ADAMW UPDATES   /   SELECTED EXAMPLES",19,MINT,True)
    s.label(42,83,"The opponent just passed. Should Qwen pass too?",37,PAPER,True,1280)
    for i,r in enumerate(data["cases"]):
        y = 116+281*i
        board(s,31,y,265,r)
        color = GREEN if r["margin"]<0 and r["action"]!="pass" else RUST
        s.label(326,y+34,r["status"],27,color,True)
        s.label(594,y+34,r["description"],23,INK,True,793)
        for x,label in ((326,"Move"),(532,"Qwen"),(827,"After noise"),(1147,"Visits")):
            s.label(x,y+81,label,21,MUTED,True)
        for j,(move,kind) in enumerate(((r["placement"],"compared"),("pass","passed"))):
            line = y+120+37*j
            choice = r[kind]
            s.label(326,line,move,23,INK,True)
            s.label(532,line,f"{choice['raw']:.3%}",22,INK)
            s.label(827,line,f"{choice['mixed']:.2%}",22,INK)
            s.label(1147,line,f"{choice['visits']}/{data['trials']}",22,INK,True)
        s.label(326,y+200,"Root move tried on each simulation, from left to right",20,MUTED)
        for k,move in enumerate(r["sequence"]):
            x = 326+65*k
            ink = RUST if move=="pass" else GREEN if move==r["action"] else MUTED
            s.rect(x,y+214,60,37,ink,6)
            s.label(x+30,y+240,move,19,PAPER,True,center=True)
        s.line(37,y+270,1403,y+270,"#b7c8bf",1)
    s.label(41,993,"A ring marks a played stone. In the last case, pass was played and no stone was placed.",22,INK,True,1358)
    s.label(41,1024,"Each tile is one simulation. Brown marks pass. The final row compares pass with the first placement tried.",20,MUTED,width=1358)
    s.rect(1323,38,61,40,OCHRE,6)
    s.label(1353,66,"9×9",20,INK,True,center=True)
    return s.raster()
