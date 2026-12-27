"""Show both sides of every game completed before the first change in scheduling."""
from html import escape

from .az_report import GIT, LINK, SCHEDULE
from .go import State, coordinate, verify_replay
from .verbal import NAME

EVIDENCE = GIT+"/blob/main/results/checks/"+SCHEDULE.name


def perspective(s,d,score):
    """Distinguish the sampled first pass from a terminal response selected by search."""
    last = s.moves[-1]
    actor = "Black" if s.turn==1 else "White"
    return {"board":list(s.rows),"actor":actor,"ply":len(s.moves)+1,"last":coordinate(9,last),
            "prompt":d["text"]["prompt"],"answer":d["text"]["reason"],"stop":d["text"]["stop"],
            "tokens":len(d["text"]["tokens"])-1,"visits":d["visits"][-1],"budget":sum(d["visits"]),
            "policy":d["policy"][-1],"q":d["q"][-1],"value":d["value"],"legal":len(d["legal"]),
            "empty":sum(line.count(".") for line in s.rows),"score":s.turn*score}


def early(record):
    """No selection by prose quality. Analyze just the complete games at this recorded pause."""
    from .az_model import verify_decision
    from .az_tokens import Codec

    if record["id"]!=NAME or record["updates"]:
        raise ValueError("This illustration is before optimization")
    codec = Codec()
    games = []
    for i,g in enumerate(record["games"]):
        s = State(9)
        states = []
        for m,d in zip(g["moves"],g["decisions"],strict=True):
            if "winner" in g:
                verify_decision(codec,s,d,m,record["config"]["trials"])
            states.append(s)
            s = s.play(m)
        if s.done!=("winner" in g):
            raise ValueError("Missing or fabricated terminal score")
        if not s.done:
            continue
        if (s.margin!=g["margin"] or s.winner!=g["winner"] or s.margin!=verify_replay(9,g["moves"])
                or g["index"]!=i or g["moves"][-2:]!=[81,81]):
            raise ValueError("Inconsistent terminal position")
        a,b = [perspective(state,d,g["margin"])
               for state,d in zip(states[-2:],g["decisions"][-2:],strict=True)]
        if (b["visits"]!=b["budget"] or b["q"]!=1 or b["score"]<=0 or a["score"]>=0
                or a["board"]!=b["board"]):
            raise ValueError("Check the terminal edge from the current player's perspective")
        # These checks make the interpretation traceable to the exact output and current board.
        if "We are Black now" in b["answer"] and b["actor"]=="White":
            issue = "Qwen says it is Black. The prompt and rules both say White is to move."
        elif "4 empty points" in b["answer"] and "only move available" in b["answer"]:
            issue = (f"Qwen says there are four empty points and only one move. There are {b['empty']} "
                     f"empty points and {b['legal']} legal actions including pass.")
        else:
            raise ValueError("Review the factual check for this transcript")
        games.append({"game":i,"id":g["id"],"moves":[coordinate(9,x) for x in g["moves"]],
                      "prior":a,"last":b,"margin":abs(g["margin"]),"winner":b["actor"],"issue":issue})
    return sorted(games,key=lambda x:(len(x["moves"]),x["game"]))


def summary(games):
    """The first pass opened an opportunity. The second pass actually ended play."""
    outcomes = " ".join(f"{', '.join(e['moves'])} gave {e['winner']} a win by {e['margin']:g}."
                        for e in games)
    return (f"Before the first update, {len(games)} self-play games had finished at the scheduling check. "
            +outcomes+" In each, search found the winning second pass despite a factual mistake in "
            "Qwen’s English answer. The first pass let the opponent end the game. These are training "
            "positions and cannot establish improvement over the starting model.")


def markdown(games,full=False):
    """Use verbatim, untruncated answers and escape model content before placing it in Markdown."""
    lines = ["### A correct move can follow a wrong explanation",summary(games),
             f"[All prompts, token IDs, visits and outcomes]({EVIDENCE}) · [Experiment]({LINK})"]
    for e in games:
        lines.append(f"**{' → '.join(e['moves'])} · {e['winner']} won by {e['margin']:g}**")
        lines.append(e["issue"])
        for key in ("prior","last"):
            row = e[key]
            role = "First pass" if key=="prior" else "Winning reply"
            lines.append(f"{role} · {row['actor']} · {row['policy']:.2%} prior probability of pass · "
                         f"{row['visits']}/{row['budget']} visits · mean return {row['q']:+.3f} for the mover.")
            title = f"{row['actor']} before passing · {row['tokens']:,} generated tokens"
            text = (("<pre>"+escape(row["prompt"])+"</pre>\n") if full else "")
            text += "<pre>"+escape(row["answer"],quote=False)+"</pre>"
            lines.append(f"**{title}**\n\n{text}" if full else f"<details><summary>{title}</summary>\n\n{text}\n</details>")
    return "\n\n".join(lines)


def figure(games):
    """Fixed paired boards and linear probability/visit scales for both real games."""
    from .visuals import CREAM, GREEN, INK, MINT, MUTED, OCHRE, PAPER, RUST, Sheet, board

    if len(games)!=2:
        raise ValueError("Check layout for a different number of games")
    s = Sheet(1440,758,CREAM)
    s.rect(0,0,1440,104,INK)
    s.label(42,40,"QWEN   /   FIRST TWO COMPLETED SELF-PLAY GAMES   /   BEFORE ADAMW",19,MINT,True)
    s.label(42,83,"One board, two passes, opposite outcomes",37,PAPER,True)
    s.label(1145,68,"9 × 9  •  area scoring",25,OCHRE,True,258)
    for i,e in enumerate(games):
        y = 116+281*i
        board(s,31,y,265,{"board":e["prior"]["board"]})
        s.label(326,y+38,"  →  ".join(e["moves"]),30,INK,True,574)
        s.label(955,y+38,f"{e['winner']} won by {e['margin']:g} points",28,GREEN,True,415)
        s.label(326,y+84,"Player",21,MUTED,True)
        s.label(547,y+84,"Pass before search",21,MUTED,True)
        s.label(906,y+84,"Pass visits",21,MUTED,True)
        s.label(1242,y+84,"Mean return",21,MUTED,True)
        for j,key in enumerate(("prior","last")):
            r = e[key]
            line = y+126+47*j
            color = RUST if r["score"]<0 else GREEN
            s.label(326,line,r["actor"]+" · "+("loss" if j==0 else "win"),23,color,True)
            for x,ratio,value in ((547,r["policy"],f"{r['policy']:.2%}"),
                                  (906,r["visits"]/r["budget"],f"{r['visits']}/{r['budget']}")):
                s.rect(x,line-15,200,13,"#d4e0da",2)
                if ratio:
                    s.rect(x,line-15,200*ratio,13,color,2)
                s.label(x+218,line,value,20,color,True)
            s.label(1242,line,f"{r['q']:+.3f}",21,color,True)
        s.label(326,y+226,e["issue"],20,INK,width=1067)
        s.line(37,y+270,1403,y+270,"#b7c8bf",1)
    s.label(41,712,"Both bars use a 0–100% scale. Mean return is for passing, from the player’s perspective.",22,INK,True,1358)
    s.label(41,743,"Search chose winning replies despite factual errors in the explanations. Both sides used the same initial weights.",20,MUTED,width=1358)
    return s.raster()
