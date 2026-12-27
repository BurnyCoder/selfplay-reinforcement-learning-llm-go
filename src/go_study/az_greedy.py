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
SAMPLED = RESULTS/"checks"/"language-sampling.json"
URL = "https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/results/checks/language-greedy.json"


def checked(raw):
    """Check Qwen's complete root and unfinished leaf outputs against the saved IDs."""
    from .az_tokens import Codec

    codec = Codec()
    first = raw["completed"][0]
    if (raw["checkpoint"]["updates"]!=0 or raw["run_id"]==NAME or
            raw["initial_sha256"]!=read_json(az_interrupted.FILE)["initial_sha256"] or
            first["prompts"]!=codec.diagram_prefix(State(9)) or raw["at"]<raw["explaining"]["at"]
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
    return first,unfinished


def greedy(raw):
    """Report the original greedy trial, including its non-terminating prefixes."""
    first,unfinished = checked(raw)
    if raw["at"]!=raw["explaining"]["at"]:
        raise ValueError("Check interruption time")
    pending = raw["explaining"]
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

def sampled(raw):
    """Count every unfinished sequence and verify the allocation failure against the last event."""
    first,unfinished = checked(raw)
    error = raw["error"]
    if (error["at"]!=raw["at"] or "CUDA error: out of memory" not in error["message"]
            or error["sequence"]!=raw["events"] or not unfinished
            or "Black has 7 blocks" not in first["reasons"] or "checkmate" not in first["reasons"]):
        raise ValueError("Check allocation failure or the opening facts")
    count = len(raw["explaining"]["tokens"])
    n = len(unfinished)
    p = softmax(np.array(first["logits"]))
    length = len(first["tokens"])-1
    summary = (f"Sampling until Qwen stopped. The empty-board response ended naturally after {length} tokens. "
               f"Qwen gave pass {p[-1]:.2%} before search and estimated Black’s value at {first['values']:+.3f}. "
               f"In a later batch {count-n}/{count} replies ended and {n} were still in progress at the last snapshot. "
               f"The longest unfinished prefix contained {max(map(len,unfinished)):,} tokens. "
               "The GPU ran out of memory before the first move. No training update followed.")
    return {"id":raw["run_id"],"summary":summary,"reason":first["reasons"],"tokens":first["tokens"],
            "length":length,"unfinished":n,"at":raw["at"],"prompt":first["prompts"],"policy":p.tolist(),
            "wdl":first["wdl"],"value":first["values"],"resources":raw["resources"],
            "check":"The board was empty. Qwen invented blocks for both colors and discussed checkmate, "
                    "which is not a Go rule. White’s bonus is a score adjustment."}


def write_sample(x,folder):
    """Keep the text and counts including rows that never reached either readout."""
    from .reports import resources, save

    evidence = ("[Saved input, replies, hardware and error](../../../results/checks/language-sampling.json) · "
                "[Memory review](../../reviews/35-decode-acceleration.md) · "
                "[Rules](https://tromp.github.io/go.html)")
    lesson = ("An unrelated decoder timing task overlapped part of the run and had finished before this error. "
              "Both shared the GPU, so the peaks include that workload. "
              "The old decoder continued extending the cache for every row after individual replies ended. "
              "In the follow-up, remove completed rows and give exact stone lists and last-move facts. "
              "Changing inputs and memory handling together precludes attributing a speed change to one factor.")
    save(folder/"experiment.md","# Sampling with the original board diagram\n\n"+evidence+"\n\n"+x["summary"]+
         "\n\n## Exact first prompt and response\n\n<pre>"+escape(x["prompt"],quote=False)+"</pre>\n\n<pre>"+
         escape(x["reason"],quote=False)+"</pre>\n\n"+x["check"]+"\n\n"+lesson+"\n\n"+resources(x))
    save(folder/"learnings.md","# Where the first sampled search failed\n\n"+x["summary"]+"\n\n"+x["check"]+
         "\n\n"+lesson+"\n\n"+evidence)
