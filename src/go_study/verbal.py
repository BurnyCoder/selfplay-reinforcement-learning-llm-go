"""Frozen design and source-linked comparison for the primary language player."""
import tomllib

from .registry import PROTOCOL

CFG = tomllib.loads((PROTOCOL/"language.toml").read_text(encoding="utf-8"))
NAME = CFG["run"]
_CHANGES = tomllib.loads((PROTOCOL/"numbers.toml").read_text(encoding="utf-8"))
if set(_CHANGES).intersection(CFG)!={"model","run","opening_seed"}:
    raise ValueError("The written score interface cannot change the search or training settings")
NUMBERS = CFG | _CHANGES
DIGIT_RUN = NUMBERS["run"]
_INTERVENTION = tomllib.loads((PROTOCOL/"terminal.toml").read_text(encoding="utf-8"))
if set(_INTERVENTION).intersection(CFG)!={"model","run","opening_seed"}:
    raise ValueError("Terminal replay cannot change the network or search settings")
SOLVER = CFG | _INTERVENTION
TERMINAL_RUN = SOLVER["run"]


def settings(run):
    """Select by immutable run identity, with no process-wide mutation on the second experiment."""
    return {NAME:CFG,DIGIT_RUN:NUMBERS,TERMINAL_RUN:SOLVER}[run]


def compare():
    """One set of linked method descriptions for the README, paper and browser."""
    rows = [
        ("Qwen language player","reports/language-protocol.md","Qwen vocabulary for policy and value",
         "Self-play updates LoRA from search visits and game outcomes","MCTS chooses one move","Yes, before both predictions"),
        ("AlphaZero","https://arxiv.org/pdf/1712.01815#page=3","One network, two heads",
         "Self-play from random weights","MCTS","No"),
        ("AlphaGo Zero","https://deepmind.google/blog/alphago-zero-starting-from-scratch/",
         "One Go network, two heads","Self-play from random weights","MCTS","No"),
        ("AlphaGo","https://www.nature.com/articles/nature16961","Separate policy and value networks",
         "Human games and self-play RL","MCTS with fast rollouts","No"),
        ("Qwen pilot","src/go_study/model.py","Released Qwen and two new Go heads",
         "Self-play updates adapters and heads","MCTS, or policy alone in direct tests","No")]
    return [dict(zip(("name","link","network","training","choice","reason"),row,strict=True)) for row in rows]

def diagram():
    """Trace the two branches and distinguish one move from the distribution of actions."""
    from .go import State
    from .visuals import CREAM, GREEN, INK, MINT, OCHRE, PAPER, RUST, Sheet, board

    s = Sheet(1440,638,CREAM)
    s.rect(0,0,1440,116,INK)
    s.label(42,40,"PRIMARY EXPERIMENT    /    SELF-PLAY REINFORCEMENT LEARNING",21,MINT,True)
    s.label(42,90,"How Qwen guides the search",41,PAPER,True)
    s.label(1124,86,"Qwen3.5-0.8B",28,OCHRE,True)
    board(s,39,168,216,{"board":State(CFG["size"]).rows})
    s.label(149,424,"Board + turn",21,INK,True,center=True)
    s.arrow(278,275,316)
    s.rect(332,164,293,222,INK,13)
    for y,words,pt,color in [(209,"Qwen",28,MINT),(264,"Explain until",25,PAPER),
                             (297,"message end",25,PAPER),(349,"Shared prefix",20,OCHRE)]:
        s.label(479,y,words,pt,color,True,center=True)
    s.line(625,275,664,275,GREEN,4)
    s.line(664,207,664,355,GREEN,4)
    for y,title,subtitle,color in ((207,"Move   /   policy","Legal tokens + pass",GREEN),
                                   (355,"Outcome   /   value","P(win) − P(loss)",RUST)):
        s.arrow(664,y,699)
        s.rect(713,y-58,330,116,PAPER,12)
        s.rect(713,y-58,7,116,color)
        s.label(742,y-7,title,24,color,True)
        s.label(742,y+28,subtitle,22,INK)
        s.line(1043,y,1084,y,GREEN,4)
    s.line(1084,207,1084,355,GREEN,4)
    s.arrow(1084,275,1125)
    s.rect(1141,165,258,221,GREEN,13)
    s.label(1270,222,"MCTS",33,PAPER,True,center=True)
    s.label(1270,269,f"{CFG['trials']} traversals",23,PAPER,center=True)
    s.label(1270,337,"Play one move",23,PAPER,True,center=True)
    s.line(1270,386,1270,454,INK,4)
    s.line(1270,454,478,454,INK,4)
    s.line(478,454,478,398,INK,4)
    for x in (469,487):
        s.line(478,398,x,412,INK,4)
    s.rect(39,489,1360,112,INK,12)
    s.label(68,532,"AFTER COMPLETE GAMES",21,MINT,True)
    s.label(68,574,"Fit root visits and signed results with LoRA. Use the updated Qwen for the next games.",26,PAPER,True,1255)
    return s.raster()
