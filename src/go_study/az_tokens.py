"""The primary Qwen interface. See reports/language-protocol.md and SGF FF[4] point syntax."""
import re
from functools import cached_property, lru_cache

from .go import KOMI, coordinate, points
from .language_probe import chat, chat_tokenizer
from .registry import DESIGN
from .verbal import CFG

ABC = "abcdefghi"


def point(move):
    """https://www.red-bean.com/sgf/go.html counts y from the top. Use a word for pass."""
    if not 0 <= move <= 81:
        raise ValueError("Invalid 9x9 point")
    if move == 81:
        return "pass"
    row, col = divmod(move,9)
    return ABC[col] + ABC[8-row]


def history(state):
    """Lossless changes, newest first. Include captured stones and self-capture (Silver, Table S1)."""
    changes = []
    x,o = state.stones
    for black,white in state.recent:
        delta = (x ^ black) | (o ^ white)
        edits = [("X" if black>>a & 1 else "O" if white>>a & 1 else ".")+point(a) for a in points(delta)]
        changes.append(" ".join(edits) or "pass")
        x,o = black,white
    return changes


def question(state):
    """Expose the board and prior action, leaving history, scoring and legality to the referee."""
    if state.size != 9 or state.done:
        raise ValueError("Expected a nonterminal 9x9 game")
    mover = "Black" if state.turn==1 else "White"
    last = point(state.moves[-1]) if state.moves else "none"
    previous = " / ".join(history(state)) or "none"
    rows = [key+" "+" ".join(row) for key,row in zip(ABC,state.rows,strict=True)]
    board = "  "+" ".join(ABC)+"\n"+"\n".join(rows)
    return (f"Play 9x9 Go as {mover}. X is Black, O is White, . is empty. "
            f"Area scoring, White gets {KOMI[9]} komi. Two passes end play. Last move: {last}.\n"
            f"{board}\nPrevious boards, undo newest first by restoring each listed point: {previous}.\n"
            "Use two lowercase letters for a point, column then row, or pass. "
            f"In one very short English sentence give your aim for {mover} without naming a move. "
            f"Estimate the outcome for {mover} (win, draw or loss) and choose a move.")


class Codec:
    """Use only the released vocabulary. Reject any split labels, aliases or context changes."""

    def __init__(self):
        if CFG["revision"] != DESIGN["post"]["revision"]:
            raise ValueError("Unregistered tokenizer")
        self.tok = chat_tokenizer()
        self.ids = lru_cache(maxsize=16384)(self._ids)
        self.moves = self.labels(CFG["move_suffix"],[" "+point(i) for i in range(82)])
        self.outcomes = self.labels(CFG["outcome_suffix"],CFG["outcomes"])
        if len(set(self.moves+self.outcomes)) != 85:
            raise ValueError("Repeated labels")
        self.suffixes = [self.ids(CFG[f"{k}_suffix"]) for k in ("move","outcome")]
        self.period, = self.ids(".")

    def mapping(self):
        return [{"action":m,"point":coordinate(9,m),"code":" "+point(m),"token_id":token}
                for m,token in enumerate(self.moves)]

    def labels(self, cue, words):
        """Check the precise leading-space tokens in their actual suffix context."""
        result = []
        prefix = self.ids(cue)
        for word in words:
            label, = self.ids(word)
            if self.ids(cue+word) != prefix+[label] or self.decode([label]) != word:
                raise ValueError(f"Unstable answer token {word!r}")
            result.append(label)
        return result

    def _ids(self, text):
        """Never mutate these cached lists. Append by concatenation to preserve actor IDs."""
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, tokens):
        return self.tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)

    def prefix(self, state):
        """Disable template thinking and elicit only a short public answer."""
        return chat(self.tok,question(state))+"Reason:"

    @cached_property
    def allowed(self):
        """Filter byte-level BPE spellings. Only the first token must start with a space."""
        vocab = self.tok.get_vocab()
        first, rest = (frozenset(idx for token, idx in vocab.items() if re.fullmatch(pattern,token))
                       for pattern in ("Ġ[A-Za-z]+","Ġ?[A-Za-z]+"))
        return first, rest, rest | {self.period}

    def mask(self, position):
        return self.allowed[0 if not position else 1 if position<CFG["reason_min"] else 2]

    def validate(self, reason):
        """Retain incomplete reasoning honestly and rule out smuggled prompts or multiple turns."""
        if (not reason or len(reason)>CFG["reason_limit"] or self.period in reason[:-1]
                or any(x not in self.mask(i) for i,x in enumerate(reason))):
            raise ValueError("Reason outside the grammar")
        if reason[-1] == self.period:
            return "period"
        if len(reason) != CFG["reason_limit"]:
            raise ValueError("Unexplained short reason")
        return "limit"

    def branches(self, prompt, reason):
        """Keep the original BPE sequence even if decoding and retokenizing would merge tokens."""
        self.validate(reason)
        joint = self.ids(prompt) + list(reason)
        return [joint + suffix for suffix in self.suffixes]


def scores(hidden, vocab, move_ids, outcome_ids):
    """Even rows prompt for a point. Odd rows prompt for an outcome, always for the mover."""
    from .learning import project_rows

    policy = project_rows(hidden[::2],vocab,move_ids)
    wdl = project_rows(hidden[1::2],vocab,outcome_ids).softmax(-1)
    return policy, wdl[:,0]-wdl[:,2], wdl
