"""A single, executable recommendation. Pure referee and grammar code, with no model calls.

Local design and distinctions from Gumbel AlphaZero are in reports/language-protocol.md.
The policy, replay verifier and teacher-forced update share this prefix grammar.
"""
import math
import re
import tomllib
from dataclasses import dataclass

from .go import action, coordinate
from .gumbel_audit import verify
from .language_probe import board_text, chat
from .registry import PROTOCOL

CFG = tomllib.loads((PROTOCOL/"language.toml").read_text(encoding="utf-8"))
NAME = CFG["run"]


def compare():
    """One set of linked method descriptions for the README, paper and browser."""
    rows = [
        ("AlphaGo","https://www.nature.com/articles/nature16961","Separate policy and value networks",
         "Human games and self-play RL","MCTS with fast rollouts","No"),
        ("AlphaGo Zero","https://deepmind.google/blog/alphago-zero-starting-from-scratch/",
         "One Go network, two heads","Self-play from random weights","MCTS","No"),
        ("AlphaZero","https://arxiv.org/pdf/1712.01815#page=3","One network, two heads",
         "Self-play from random weights","MCTS","No"),
        ("Qwen pilot","src/go_study/model.py","Released Qwen and two new Go heads",
         "Self-play updates adapters and heads","MCTS, or policy alone in direct tests","No"),
        ("Qwen language player","reports/language-protocol.md","Qwen, Go heads and language output",
         "Self-play with search, outcome and verifiable move rewards",
         "Qwen chooses one searched move","Yes, before the move")]
    return [dict(zip(("name","link","network","training","choice","reason"),row,strict=True)) for row in rows]


def candidates(s,d):
    """Expose the visited set only. The game rules supply features, never the winning move."""
    own = int(s.turn==-1)
    options = {}
    for a,count in enumerate(d["visits"]):
        if not count:
            continue
        if a not in s.placements or count<0:
            raise ValueError("Invalid searched candidate")
        stones = s.placements[a]
        took = int(s.stones[1-own].bit_count()>stones[1-own].bit_count())
        lost = int(stones[own].bit_count()<s.stones[own].bit_count()+int(a!=s.pass_move))
        options[coordinate(s.size,a)] = {"visits":int(count),"features":[took,lost,int(a==s.pass_move)]}
    if not options:
        raise ValueError("A language action requires search")
    return options


def question(s,d):
    """No expert, unseen future move or result. Provide the actual search counts to the decoder."""
    offered = ", ".join(f"{name} ({info['visits']})" for name,info in candidates(s,d).items())
    return (board_text(s)+"\nA placement is not a pass. Surround enemy stones to capture them. "
            "Aim for more stones and surrounded empty space than the opponent."
            "\nSearched legal moves (visits): "+offered+
            "\nChoose exactly one listed move. First explain your aim on this board in one short "
            "English sentence without coordinates. Predict whether the move removes an enemy stone. "
            "Finish with one coordinate or pass. Format:\nReason: <short sentence>\nCaptures: yes or no\nMove: <move>")


def rewards(z,value,options,move,correct):
    """Separate the verifiable claim from the tactical preference. Only z trains the value head."""
    delta = {name:o["features"][0]-o["features"][1] for name,o in options.items()}
    center = sum(delta.values())/len(delta)
    base = z-value
    return {"reason":base,"claim":base+CFG["claim_bonus"]*(1 if correct else -1),
            "move":base+CFG["capture_bonus"]*(delta[move]-center)}


@dataclass(frozen=True)
class Step:
    """A coordinate prefix may keep several candidate completions in each token group."""
    field: str
    ids: tuple
    groups: tuple = ()


class Grammar:
    """Generate an English sentence, a binary prediction and one canonical GTP move."""

    def __init__(self,tok):
        self.tok = tok
        # The pinned byte-level tokenizer uses Ġ for a space. Verify the one-token fields explicitly.
        def single(piece):
            token, = tok.encode(piece,add_special_tokens=False)
            if tok.decode([token])!=piece:
                raise ValueError(f"Unstable token {piece!r}")
            return token

        self.period = single(".")
        self.yes,self.no = single(" yes"),single(" no")
        self.fields = [tok.encode(label,add_special_tokens=False) for label in ("\nCaptures:","\nMove:")]
        self.columns = {c:single(" "+c) for c in (*"ABCDEFGHJ","pass")}
        self.rows = {c:single(c) for c in "123456789"}
        vocab = tok.get_vocab()
        words = sorted(i for k,i in vocab.items() if re.fullmatch("Ġ?[A-Za-z]+",k))
        starts = sorted(i for k,i in vocab.items() if re.fullmatch("Ġ[A-Za-z]+",k))
        self.start = Step("reason",tuple(starts))
        self.body = Step("reason",tuple(words))
        self.end = Step("reason",tuple([*words,self.period,single(",")]))
        self.allowed = {id(step):frozenset(step.ids) for step in (self.start,self.body,self.end)}

    def next(self,tokens,opts):
        """Return the next constrained transition or None only after a complete move."""
        if self.period not in tokens:
            if len(tokens)>=CFG["reason_limit"]:
                return Step("fixed",(self.period,))
            return self.start if not tokens else self.body if len(tokens)<3 else self.end
        k = tokens.index(self.period)+1
        for i,label in enumerate(self.fields):
            if len(tokens)<k+len(label):
                return Step("fixed",(label[len(tokens)-k],))
            k += len(label)
            if i==0:
                if len(tokens)==k:
                    return Step("claim",(self.no,self.yes))
                k += 1
        if len(tokens)==k:
            letters = sorted({m if m=="pass" else m[0] for m in opts})
            groups = tuple(tuple(m for m in opts if m.startswith(c)) for c in letters)
            return Step("move",tuple(self.columns[c] for c in letters),groups)
        if tokens[k]==self.columns["pass"] or len(tokens)==k+2:
            return None
        names = [m for m in opts if m!="pass" and self.columns[m[0]]==tokens[k]]
        return Step("move",tuple(self.rows[m[1]] for m in names),tuple((m,) for m in names))

    def prompt(self,s,d):
        """Qwen's standard non-thinking chat template precedes the public answer."""
        return chat(self.tok,question(s,d))+"Reason:"

    def path(self,tokens,opts):
        """Replay the grammar from scratch, rejecting extra tokens and impossible transitions."""
        steps = []
        for i,token in enumerate(tokens):
            step = self.next(tokens[:i],opts)
            if step is None or token not in self.allowed.get(id(step),step.ids):
                raise ValueError("Token outside the one-move grammar")
            steps.append(step)
        if self.next(tokens,opts) is not None:
            raise ValueError("Incomplete turn")
        return steps

    def output(self,s,d,tokens,logp):
        """The transcript is the actual token sequence. No move replacement or post-hoc prose."""
        opts = candidates(s,d)
        steps = self.path(tokens,opts)
        for step,p in zip(steps,logp,strict=True):
            if (p is None)!=(step.field=="fixed") or (p is not None and (not math.isfinite(p) or p>0)):
                raise ValueError("Invalid conditional probability or loss mask")
        answer = "Reason:"+self.tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        reason,claim,move = answer.split("\n")
        name = move.removeprefix("Move: ")
        if name not in opts or claim not in ("Captures: yes","Captures: no"):
            raise ValueError("Answer did not name one visited move")
        prediction = claim=="Captures: yes"
        truth = bool(opts[name]["features"][0])
        return {"prompt":self.prompt(s,d),"answer":answer,"tokens":tokens,"logp":logp,
                "move":name,"claim":prediction,"captures":truth,"correct":prediction==truth,
                "reason":reason.removeprefix("Reason: "),"limited":tokens.index(self.period)==CFG["reason_limit"]}


def check_turn(grammar,s,move,d,seed):
    """Audit the numerical recommendation and the sampled action separately on every turn."""
    if d["legal"]!=list(s.placements) or move not in s.placements or not d["visits"][move]:
        raise ValueError("Unsearched or illegal move")
    verify(d["recommendation"],d,CFG["trials"],seed)
    t = d["text"]
    if grammar.output(s,d,t["tokens"],t["logp"])!=t or action(s.size,t["move"])!=move:
        raise ValueError("Played a different move from the generated answer")
