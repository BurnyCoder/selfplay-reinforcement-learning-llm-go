"""Pure text inputs and a fixed one-token move code for both released tokenizers.

See https://huggingface.co/docs/tokenizers/api/tokenizer for raw non-chat encoding.
"""
import string
from pathlib import Path

from tokenizers import Tokenizer

from .go import State, coordinate
from .registry import CACHE, DESIGN


def snapshot(start):
    """Match the pinned Hugging Face cache layout without fetching weights on import."""
    cfg = DESIGN["base" if start == "random" else start]
    return CACHE / ("models--" + cfg["id"].replace("/", "--")) / "snapshots" / cfg["revision"]


def fetch(*, tokenizers_only=False):
    """Fetch only the two registered revisions, in execution order."""
    from huggingface_hub import snapshot_download

    # Keep the same snapshot paths for offline verification and full runs.
    # https://huggingface.co/docs/huggingface_hub/guides/download#filter-files-to-download
    files = ["config.json", "tokenizer.json", "tokenizer_config.json",
             "chat_template.jinja", "merges.txt", "vocab.json"]
    for start in DESIGN["order"]:
        cfg = DESIGN[start]
        path = snapshot_download(cfg["id"], revision=cfg["revision"], cache_dir=CACHE,
                                 allow_patterns=files if tokenizers_only else None)
        if Path(path).resolve() != snapshot(start).resolve():
            raise ValueError(f"Unexpected cache result for {start}")


class BoardCodec:
    """Check all actual input IDs. A one-letter code labels an action, not a literal coordinate."""

    def __init__(self, size):
        self.size = size
        self.paths = [snapshot(name)/"tokenizer.json" for name in DESIGN["order"]]
        self.tokenizers = [Tokenizer.from_file(str(path)) for path in self.paths]
        text = State(size).prompt
        codes, ids = [], []
        # The fixed character order is independent of model likelihoods or match scores.
        for char in string.ascii_letters + string.digits + string.punctuation:
            base = self._encode([text])[0]
            extended = self._encode([text+char])[0]
            if extended[:-1] == base and extended[-1] not in ids:
                codes.append(char)
                ids.append(extended[-1])
            if len(ids) == size**2+1:
                break
        if len(ids) != size**2+1:
            raise ValueError("Insufficient unambiguous single-token move codes")
        self.ids, self.codes = ids, codes
        self.verify_suffix(text)
        self.verify_suffix(State(size).play(size**2).prompt)

    def _encode(self, prompts):
        encodings = [[record.ids for record in tok.encode_batch(prompts, add_special_tokens=False)]
                     for tok in self.tokenizers]
        if encodings[0] != encodings[1]:
            raise ValueError("Checkpoint tokenizers disagree on the actual board input")
        return encodings[0]

    def verify_suffix(self, prompt):
        """Guard against a token merging with its preceding prompt suffix."""
        prefix, *extended = self._encode([prompt] + [prompt+c for c in self.codes])
        if extended != [prefix+[i] for i in self.ids]:
            raise ValueError("Move code does not append exactly one registered token")

    def mapping(self):
        return [{"action": i, "point": coordinate(self.size, i), "code": c, "token_id": tid}
                for i, (c, tid) in enumerate(zip(self.codes, self.ids, strict=True))]

    def encode(self, prompts):
        """Right-padding is outside the causal prefix used by the last real token."""
        rows = self._encode(prompts)
        width = max(map(len, rows))
        return [r + [0]*(width-len(r)) for r in rows], [len(r)-1 for r in rows]
