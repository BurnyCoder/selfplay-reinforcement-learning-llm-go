"""The primary Qwen interface. See reports/language-protocol.md and SGF FF[4] point syntax."""
from functools import lru_cache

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
            f"Explain in English how {mover} should approach this position. Reason about the board, "
            "possible plays and their consequences as needed. Leave the final move and outcome "
            "estimate to the separate prompts after your explanation.")


class Codec:
    """Use only the released vocabulary. Reject any split labels, aliases or context changes."""

    def __init__(self):
        if CFG["revision"] != DESIGN["post"]["revision"]:
            raise ValueError("Unregistered tokenizer")
        self.tok = chat_tokenizer()
        # The tokenizer may enumerate added tokens on every length query. It stays frozen.
        self.vocab_size = len(self.tok)
        self.ids = lru_cache(maxsize=16384)(self._ids)
        self.moves = self.labels(CFG["move_suffix"],[" "+point(i) for i in range(82)])
        self.outcomes = self.labels(CFG["outcome_suffix"],CFG["outcomes"])
        if len(set(self.moves+self.outcomes)) != 85:
            raise ValueError("Repeated labels")
        self.suffixes = [self.ids(CFG[f"{k}_suffix"]) for k in ("move","outcome")]
        # Qwen's chat EOS and underlying text EOS differ. See reports/reviews/33-natural-end.md.
        self.ends = (self.tok.eos_token_id,self.tok.pad_token_id)
        if (CFG["reason_stop"]!="eos" or None in self.ends or
                [self.decode([i]) for i in self.ends]!=["<|im_end|>","<|endoftext|>"]):
            raise ValueError("Unexpected Qwen chat or text terminator")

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
        """Use the chat template to request a public explanation of the current board."""
        return chat(self.tok,question(state))+"Reason:"

    def validate(self, reason):
        """Keep exactly the generated tokens through Qwen's first natural stop, including EOS."""
        if (not reason or reason[-1] not in self.ends or any(x in self.ends for x in reason[:-1])
                or any(type(x) is not int or not 0<=x<self.vocab_size for x in reason)):
            raise ValueError("Reason must end with exactly one terminal EOS")
        return "eos"

    def branches(self, prompt, reason):
        """Keep the original BPE sequence even if decoding and retokenizing would merge tokens."""
        self.validate(reason)
        # The next cues belong to the same assistant message. Only the stop marker is omitted.
        joint = self.ids(prompt) + list(reason[:-1])
        return [joint + suffix for suffix in self.suffixes]


def scores(hidden, vocab, move_ids, outcome_ids):
    """Even rows prompt for a point. Odd rows prompt for an outcome, always for the mover."""
    from .learning import project_rows

    policy = project_rows(hidden[::2],vocab,move_ids)
    wdl = project_rows(hidden[1::2],vocab,outcome_ids).softmax(-1)
    return policy, wdl[:,0]-wdl[:,2], wdl
