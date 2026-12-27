"""Reproduce the empty-board response and quantify the stalled leaf batch."""
from collections import Counter
from html import escape

import numpy as np

from . import az_interrupted
from .go import State
from .records import read_json
from .registry import RESULTS
from .search import softmax
from .verbal import NAME

FILE = RESULTS/"checks"/"language-greedy.json"
URL = "https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-greedy.json"


def greedy(raw):
    """Check Qwen's complete root and unfinished leaf outputs against the saved IDs."""
    from .az_tokens import Codec

    codec = Codec()
    first = raw["completed"][0]
    if (raw["checkpoint"]["updates"]!=0 or raw["run_id"]==NAME or
            raw["initial_sha256"]!=read_json(az_interrupted.FILE)["initial_sha256"] or
            first["prompts"]!=codec.prefix(State(9)) or raw["at"]!=raw["explaining"]["at"]
            or raw["reason_prompts"]["sequence"]>=raw["explaining"]["sequence"]):
        raise ValueError("Wrong launch, starting weights or time")
    for record in raw["completed"]:
        if (codec.validate(record["tokens"])!=record["stops"] or
                codec.decode(record["tokens"][:-1])!=record["reasons"] or
                not np.isclose(record["values"],record["wdl"][0]-record["wdl"][2],atol=1e-7)):
            raise ValueError("Inconsistent recorded explanation")
    pending = raw["explaining"]
    unfinished = []
    for t,s in zip(pending["tokens"],pending["reasons"],strict=True):
        if codec.decode(t)!=s:
            raise ValueError("Different streamed answer")
        if t[-1] not in codec.ends:
            unfinished.append(t)
    # Descriptive, post hoc count. This was never a stopping threshold.
    width = 14
    frequency = max(Counter(tuple(t[i:i+width]) for i in range(len(t)-width+1)).most_common(1)[0][1]
                    for t in unfinished)
    n,total = len(unfinished),len(pending["tokens"])
    p = softmax(np.array(first["logits"]))
    length = len(first["tokens"])-1
    summary = (f"Greedy decoding without a cutoff. Qwen ended its empty-board explanation after {length} tokens. "
               f"Before search it assigned pass {p[-1]:.2%} and estimated Black’s value at {first['values']:+.3f}. "
               f"On a later batch {n}/{total} replies were still running when we stopped the worker. "
               f"One sequence of {width} tokens appeared {frequency} times in one unfinished reply. "
               "The search never selected a move. No game or optimizer update was completed.")
    if "last move, which is a pass" not in first["reasons"] or "Last move: none." not in first["prompts"]:
        raise ValueError("Recheck the board claim")
    return {"id":raw["run_id"],"summary":summary,"reason":first["reasons"],"tokens":first["tokens"],
            "length":length,"unfinished":n,"at":raw["at"],"prompt":first["prompts"],"policy":p.tolist(),
            "wdl":first["wdl"],"value":first["values"],"resources":raw["resources"],
            "check":"Qwen correctly calls the board empty, then invents a previous pass. The prompt says “Last move: none.”"}


def markdown(x):
    """A completed answer in a stalled search is separate from completed decisions."""
    return (f"### The first uncapped explanation\n\n{x['summary']} "
            f"[Full prompt, predictions and unfinished replies]({URL}).\n\n"
            f"<pre>{escape(x['reason'],quote=False)}</pre>\n\n**Board check.** {x['check']}")


def write(x,folder):
    """Keep the original run ID and link to the follow-up with changed sampling."""
    from .reports import resources, save

    lesson = ("We stopped after observing repeated claims about points outside the board, including `e14` "
              "and `k5`. The process had not reached the next recoverable turn for its requested pause. "
              "No partial reply was used. Repetition in this batch does not prove that the answers would "
              "never end. The follow-up uses [Qwen’s public text settings](../../language-protocol.md) "
              "with the same starting weights, fresh replay and no limit on response length.")
    save(folder/"experiment.md","# Unbounded greedy decoding\n\n"+markdown(x)+"\n\n"+lesson+
         "\n\n"+resources(x))
    save(folder/"learnings.md","# What went wrong during search\n\n"+x["summary"]+"\n\n"+lesson+
         "\n\n[Raw evidence and board check](experiment.md)")
