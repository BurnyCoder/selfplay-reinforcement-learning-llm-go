"""Two post hoc decisions after a pass. Replay the search and score only the immediate alternative."""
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
            or history[-2]!=spec.size**2 or history[-1]==history[-2]):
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
    return {"id":item["game"],"ply":n,"board":list(s.rows),"actor":"Black" if s.turn==1 else "White",
            "margin":margin,"status":"Avoided a loss" if margin<0 else "Missed a win",
            "played":choice(move),"passed":choice(a),"action":coordinate(spec.size,move),"move":move,
            "q":q,"value":d["value"],"sequence":[coordinate(spec.size,x) for x in trace["sequence"]],
            "answer":d["text"]["reason"],"prompt":d["text"]["prompt"],"tokens":len(d["text"]["tokens"])-1}


def surface(data):
    """Link both real searches to the same frozen actor and check the quoted errors."""
    from .az_model import codec_for, specification

    first = read_json(path(NAME))
    if (data["run"]!=NAME or data["actor"]!=first["exports"]["first"]
            or data["updates"]!=first["training"]["updates"]):
        raise ValueError("Wrong block or adapter")
    spec,codec = specification(),codec_for(NAME)
    a,b = [decision(item,spec,codec) for item in data["cases"]]
    if (a["margin"]>=0 or a["q"]!=-1 or b["margin"]<=0 or b["q"] is not None
            or "three-in-a-line pass" not in a["answer"] or "extra points per pass" not in b["answer"]):
        raise ValueError("Recheck the outcome and the factual checks")
    a["issue"] = "The proposed third consecutive pass is impossible. A second pass ends the game."
    b["issue"] = (f"Passing awards no points. White gets {KOMI[spec.size]:g} points of komi once, "
                  "regardless of how often either player passes.")
    for row in (a,b):
        action = row["action"]
        row["description"] = (f"{row['actor']} on move {row['ply']} played {action}. A pass would have "
                              f"{'lost' if row['margin']<0 else 'won'} by {abs(row['margin']):g} points.")
    return {"cases":[a,b],"updates":data["updates"],"trials":spec.trials,
            "summary":(f"After {data['updates']} AdamW updates, both players used the same Qwen weights. "
                       f"{a['description']} {b['description']} These examples were selected after inspection. "
                       "The scores describe the immediate alternative only."),
            "method":(f"Self-play mixed {CFG['noise_fraction']:.0%} Dirichlet noise into the probabilities "
                      f"before search. After move {CFG['sampling_moves']}, the most visited move was played. "
                      "Evaluation adds no noise.")}
