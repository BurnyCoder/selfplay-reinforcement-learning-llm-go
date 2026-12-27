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
    """Check all visits, values, activation-free predictions and the single sampled move."""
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
            or [c.move for c in choices]!=raw["all_actions"]
            or any(restored[k]!=raw["decision"][k] for k in restored if k not in ("policy","q"))
            or any(not np.allclose(restored[k],raw["decision"][k],atol=1e-12,rtol=1e-10)
                   for k in ("policy","q"))):
        raise ValueError("First turn could not be reproduced")
    return display(first)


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
                from .az_tokens import Codec

                codec = Codec()
                all_choices = reconstruct(spec,lambda s:predict(predictions,codec,s))
                raw["all_actions"] = [c.move for c in all_choices]
                result = verify(raw)
                write_json(FILE,raw)
                return result["summary"]
    raise ValueError("First move not yet available")


def markdown(x):
    """An unedited public explanation. Escape HTML in model outputs."""
    text = (f"### The first uncapped explanation\n\n{x['summary']} "
            f"[Prompt, exact output, policy and visits]({LINK}).\n\n<pre>{escape(x['reason'],quote=False)}</pre>")
    if "last move, which is a pass" in x["reason"] and "Last move: none." in x["prompt"]:
        text += ("\n\n**Board check.** Qwen correctly calls the board empty, then invents a previous pass. "
                 "The game has just started. The prompt says `Last move: none.` The generated words are "
                 "input to both predictions. They do not establish why search chose its move.")
    return text


if __name__=="__main__":
    print(capture())
