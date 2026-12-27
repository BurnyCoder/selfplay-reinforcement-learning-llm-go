"""Local restart support inside one long search. No outcomes, game actions or search labels."""
from hashlib import sha256

from safetensors.torch import save

from .records import encoded, read_json, write_json
from .verbal import CFG


def checksum(value):
    """The same canonical JSON encoder is used for journals and local recovery."""
    return sha256(encoded(value).encode("utf-8")).hexdigest()


class Answers:
    """Save just the exact tokens of an explanation when its row reaches the model's EOS."""

    def __init__(self,root,weights,seed,codec):
        if not weights:
            raise ValueError("Answer reuse requires an identified adapter")
        self.root,self.codec = root,codec
        # https://huggingface.co/docs/safetensors/api/torch#safetensors.torch.save
        # Hash the actual LoRA tensors once per actor, even for an interrupted training block.
        self.identity = checksum([getattr(codec,"configuration",CFG),seed,sha256(save(weights)).hexdigest()])

    def path(self,prompt):
        """Use a short local path even for a long question on Windows."""
        return self.root/(checksum([self.identity,prompt])+".json")

    def read(self,prompt):
        """Never reuse an incomplete response. A damaged record must be inspected."""
        path = self.path(prompt)
        if not path.exists():
            return None
        row = read_json(path)
        tokens = row["tokens"]
        if row["checksum"]!=checksum([path.stem,tokens]):
            raise ValueError("Changed answer recovery record")
        self.codec.validate(tokens)
        return tokens

    def save(self,prompt,tokens):
        """Write atomically before an unfinished peer can fail during the next step."""
        self.codec.validate(tokens)
        path = self.path(prompt)
        write_json(path,{"tokens":tokens,"checksum":checksum([path.stem,tokens])})
