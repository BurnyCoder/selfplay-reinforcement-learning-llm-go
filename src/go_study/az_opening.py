"""Reproduce the first language-guided self-play turn offline, without generating new text."""
from html import escape

import numpy as np

from .go import State, coordinate
from .records import read_json, read_lines, write_json
from .registry import DESIGN, LOGS, RESULTS, digest, stable_seed
from .rollout import game_id, record
from .search import choose
from .verbal import NAME

FILE = RESULTS/"checks"/"language-opening.json"
LINK = "https://github.com/"+DESIGN["github"]+"/blob/main/results/checks/language-opening.json"


def predict(table,codec,states):
    """Match leaf requests by their exact visible prompt. Check the original spelling and sign."""
    rows = [table[codec.prefix(s)] for s in states]
    for r in rows:
        w = r["wdl"]
        if (codec.validate(r["tokens"])!=r["stop"] or codec.decode(r["tokens"][:-1])!=r["reason"]
                or len(w)!=3 or min(w)<0 or not np.isclose(sum(w),1,atol=2e-6)
                or not np.isclose(w[0]-w[2],r["value"],atol=1e-7)):
            raise ValueError("Inconsistent archived token record")
    return [r["logits"] for r in rows],[r["value"] for r in rows],rows


def reconstruct(spec,actor):
    """Repeat the real parallel traversal order with the original opening noise streams."""
    job = spec.job
    seeds = [stable_seed(job.seed,job.start,"self-play",1,i,0) for i in range(spec.parallel)]
    return choose([State(spec.size)]*spec.parallel,actor,seeds,job.search,train=True,trials=spec.trials)


def display(c):
    """Distinguish the prior from the sampled action. Derive every measurement from the trace."""
    x = record(c,State(9))
    r, n = x["text"], len(x["text"]["tokens"])-1
    best, action = int(np.argmax(x["policy"])),coordinate(9,c.move)
    summary = (f"Black’s first turn before any Go update. Qwen ended its own explanation after {n} tokens. "
               f"It favored {coordinate(9,best)} ({x['policy'][best]:.2%}) and estimated win / draw / loss at "
               + " / ".join(f"{p:.2%}" for p in r["wdl"]) + f" (value {x['value']:+.3f}). "
               f"Self-play sampled {action} from the root visit counts. That move received {x['visits'][c.move]} "
               f"of {sum(x['visits'])} visits. A single opening does not measure playing strength.")
    return {"summary":summary,"length":n,"action":action,"visits":x["visits"],"policy":x["policy"],
            "move":c.move,"value":x["value"],**{k:r[k] for k in ("reason","prompt","tokens","wdl","stop")}}


def verify(raw):
    """Check the recorded root against all visits, leaf predictions and its sampled move."""
    from .az_model import specification, verify_decision
    from .az_tokens import Codec

    spec,codec = specification(),Codec()
    if (raw["game"]!=game_id(spec.job,1,0) or raw["run_id"]!=NAME or raw["initial_sha256"]!=
            read_json(RESULTS/"checks"/"language-cap.json")["initial_sha256"]):
        raise ValueError("Opening from an unexpected game or starting adapter")
    table = {r["prompt"]:r for r in raw["predictions"]}
    seen = set()
    def actor(states):
        seen.update(codec.prefix(s) for s in states)
        return predict(table,codec,states)
    choices = reconstruct(spec,actor)
    first = choices[0]
    restored = record(first,State(spec.size))
    verify_decision(codec,State(spec.size),raw["decision"],raw["move"],spec.trials)
    if (seen!=table.keys() or len(table)!=len(raw["predictions"]) or first.move!=raw["move"]
            or any(restored[k]!=raw["decision"][k] for k in restored if k not in ("policy","q"))
            or any(not np.allclose(restored[k],raw["decision"][k],atol=1e-12,rtol=1e-10)
                   for k in ("policy","q"))):
        raise ValueError("First turn could not be reproduced")
    row = display(first)
    visits,q = first.visits,first.q
    row.update(distinct=int(np.count_nonzero(visits)),ties=int((visits==visits.max()).sum()),
               negative=int(((visits>0)&(q<0)).sum()),q=q.tolist(),unique=len(seen),token=restored["text"]["move"])
    if ("80 points available" not in row["reason"] or "adjacent to existing ones" not in row["reason"]
            or "No move has been played" not in row["prompt"]):
        raise ValueError("Recheck the board facts for the new opening")
    initial = State(spec.size)
    empty = int(initial.legal[:-1].sum())
    row["check"] = (f"The board has {empty} empty points plus the option to pass. Qwen says 80 points and "
                    "suggests playing next to existing stones. There are none. Two consecutive passes end "
                    "play regardless of the arrangement of stones. The explanation is unreliable.")
    row["search"] = (f"The parallel opening searches used {row['unique']} distinct prompts. In the first game, "
                     f"{row['ties']} moves tied for the most visits. On {row['negative']} of the "
                     f"{row['distinct']} visited actions the backed-up value was negative for Black. "
                     "The high initial value for Black does not agree with those immediate estimates. "
                     "These are model predictions before play, not final results.")
    return row


def capture():
    """Publish only a completed first turn. Ignore startup errors before a prediction."""
    from .az_model import specification
    from .training import Workspace

    spec = specification()
    initial = digest(Workspace.for_job(spec.job).weights("start"))
    predictions = {}
    revision = None
    for path in sorted((LOGS/NAME).glob("*.jsonl.zst")):
        for e in read_lines(path):
            if e["event"]=="starting":
                predictions.clear()
                revision = e["revision"]
            if e["event"]=="prediction":
                for i,q in enumerate(e["prompts"]):
                    row = {"prompt":q,"reason":e["reasons"][i],"tokens":e["tokens"][i],"stop":e["stops"][i],
                           "value":e["values"][i],"wdl":e["wdl"][i],"logits":e["logits"][i]}
                    if predictions.setdefault(q,row)!=row:
                        raise ValueError("Conflicting repeated prediction")
            if e["event"]=="move":
                if e["ply"]!=1 or e["block"]!=1 or e["moves"]!=[e["last"]] or not revision:
                    raise ValueError("Not the first move")
                fields = ("source","legal","policy","value","visits","q","target","evaluations","text")
                raw = {k:e[k] for k in ("run_id","at","game")}
                raw.update(revision=revision,initial_sha256=initial,predictions=list(predictions.values()),
                           move=e["last"],decision={k:e[k] for k in fields})
                result = verify(raw)
                write_json(FILE,raw)
                return result["summary"]
    raise ValueError("First move not yet available")


def markdown(x):
    """An unedited public explanation. Escape HTML in model outputs."""
    text = (f"### The first completed search without a length limit\n\n{x['summary']} "
            f"[Prompt, exact output, policy and visits]({LINK}).\n\n<pre>{escape(x['reason'],quote=False)}</pre>")
    if x.get("check"):
        text += f"\n\n**Board check.** {x['check']}\n\n{x['search']}"
    return text


def highlighted(x):
    """Show six high priors plus pass and the selected move. Label the subset in the figure."""
    chosen = set(np.argsort(-np.array(x["policy"]),kind="stable")[:6].tolist())
    chosen.update((81,x["move"]))
    return sorted(chosen,key=lambda i:(-x["policy"][i],i))


def figure(x):
    """One full board for visited intersections. Every displayed bar uses an absolute 0–100% axis."""
    from .visuals import CREAM, GREEN, INK, MINT, MUTED, OCHRE, PAPER, RUST, Sheet, board

    s = Sheet(1440,660,CREAM)
    s.rect(0,0,1440,103,INK)
    s.label(42,40,"QWEN   /   FIRST COMPLETE SEARCH   /   BEFORE GO TRAINING",19,MINT,True)
    s.label(42,82,"Which move did the search play?",37,PAPER,True)
    s.label(1090,65,f"Black played {x['action']}",29,OCHRE,True,300)
    total = sum(x["visits"])
    board(s,42,128,426,{"board":State(9).rows})
    for i,n in enumerate(x["visits"][:-1]):
        if n:
            cx,cy = 42+42.6*(i%9+1),128+42.6*(9-i//9)
            if i==x["move"]:
                s.dot(cx,cy,20,RUST)
            s.dot(cx,cy,16,INK)
            s.label(cx,cy+6,str(n),17,MINT,True,center=True)
    s.label(45,592,f"Visits per point    ·    pass {x['visits'][-1]}/{total}",23,INK,True,418)
    s.label(45,625,"The ring marks the sampled point.",19,MUTED,width=418)
    s.label(528,153,"Move",21,INK,True)
    s.label(637,153,"Before search",21,GREEN,True)
    s.label(1041,153,"Share of visits",21,RUST,True)
    for i,move in enumerate(highlighted(x)):
        y = 201+47*i
        if move==x["move"]:
            s.rect(512,y-29,876,42,"#f1dfca",7)
        s.label(528,y,coordinate(9,move),21,INK,True)
        for start,value,color in ((637,x["policy"][move],GREEN),(1041,x["visits"][move]/total,RUST)):
            s.rect(start,y-15,240,13,"#d4e0da",2)
            if value:
                s.rect(start,y-15,240*value,13,color)
            s.label(start+254,y,f"{value:.2%}",19,color,True)
    s.line(525,567,1381,567,"#b7c8bf",1)
    s.label(528,596,"Top six initial probabilities, pass and the move played. Both scales run from 0 to 100%.",
            19,MUTED,width=840)
    s.label(528,630,f"{x['ties']} actions tied for most visits. The game sampled from all {total} visits.",
            21,INK,True,840)
    return s.raster()


if __name__=="__main__":
    print(capture())
