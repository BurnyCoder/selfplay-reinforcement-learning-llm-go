"""Literal digit replies for AlphaZero. The encoding is fixed in reports/numeric-protocol.md."""
import numpy as np
import torch

from .az_tokens import Codec, point
from .verbal import NUMBERS

WIDTH = 83  # 9x9 locations, pass and a single outcome for the player to move


def hard_scores(logits):
    """Use digits for control and the derivative of their expectation for the update.

    The expected digit follows https://arxiv.org/pdf/2411.02083v3#page=3 .
    The detach operation follows https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/functional.py#L2292 .
    This is deterministic and biased. No Gumbel noise or target digits enter this calculation.
    """
    if logits.ndim!=3 or logits.shape[1:]!=(WIDTH,9) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite scores for each digit at every cue")
    hard = logits.argmax(-1).float()
    if torch.is_grad_enabled():
        values = torch.arange(9,device=logits.device,dtype=torch.float32)
        mean = (logits.float().softmax(-1)*values).sum(-1)
        # Subtract first so that the forward tensor contains exactly representable integers.
        hard = hard + (mean-mean.detach())
    return hard[:,:-1], (hard[:,-1]-4)/4


class DigitCodec(Codec):
    """Predict at fixed prefixes. Earlier ratings are absent from all later inputs."""

    configuration = NUMBERS

    def __init__(self):
        super().__init__()
        if NUMBERS["digits"]!="012345678":
            raise ValueError("Unexpected rating scale")
        suffix = NUMBERS["rating_cue"]
        # Each successive prefix ends at a real cue token. Only the last one asks for value.
        prompts = []
        for action in range(WIDTH-1):
            suffix += " "+point(action)+":"
            prompts.append(suffix)
        self.cue = suffix+NUMBERS["value_cue"]
        prompts.append(self.cue)
        sequence = self.ids(self.cue)
        self.suffixes = [sequence]
        self.outcomes = self.labels(self.cue,NUMBERS["digits"])
        self.offsets = []
        for cue in prompts:
            expected = self.ids(cue)
            if (sequence[:len(expected)]!=expected or
                    self.labels(cue,NUMBERS["digits"])!=self.outcomes):
                raise ValueError("Digit token or prefix changed in context")
            self.offsets.append(len(expected)-1)
        self.alphabet = dict(zip(self.outcomes,NUMBERS["digits"],strict=True))

    def mapping(self):
        """Keep coordinate input IDs distinct from the generated score token IDs."""
        return [{**x,"cue_offset":self.offsets[x["action"]],"score_ids":self.outcomes}
                for x in super().mapping()]

    def emit(self,rows):
        """Store only selected digit logits, not a full vocabulary matrix for every cue."""
        # The selection in inference must match the tensor used by the learner exactly.
        tokens = [self.outcomes[i] for i in np.argmax(rows,axis=1)]
        return {"digit_tokens":tokens,"digits":self.decode(tokens),"digit_logits":rows}

    def parse(self,fields):
        """All ratings entering the tree come from decoding the actual token IDs."""
        ids = fields["digit_tokens"]
        matrix = np.asarray(fields["digit_logits"],dtype=np.float64)
        if (len(ids)!=WIDTH or any(type(i) is not int or i not in self.alphabet for i in ids)
                or matrix.shape!=(WIDTH,9) or not np.isfinite(matrix).all()):
            raise ValueError("Invalid emitted tokens or digit logits")
        digits = self.decode(ids)
        if (len(digits)!=WIDTH or digits!=fields["digits"]
                or digits!="".join(self.alphabet[i] for i in ids)
                or digits!="".join(map(str,matrix.argmax(-1)))):
            raise ValueError("Written scores differ from the selected next tokens")
        return [int(s) for s in digits[:-1]],(int(digits[-1])-4)/4


def ratings(d):
    """Diagnose collapsed ratings and visit ties. Weight positions equally, then legal actions."""
    from scipy.special import softmax

    row = d["text"]
    selected = np.asarray(list(map(int,row["digits"])))
    legal = np.asarray(d["legal"],dtype=int)
    raw = np.asarray(row["digit_logits"],dtype=np.float64)
    distance = np.abs(selected-softmax(raw,axis=1)@np.arange(9))
    scores = selected[legal]
    counts = np.asarray(d["visits"])[legal]
    return {"digit_levels":int(np.unique(scores).size),"constant":int(scores.min()==scores.max()),
            "rating_ties":int(np.sum(scores==scores.max())>1),"visit_ties":int(np.sum(counts==counts.max())>1),
            "action_distance":float(distance[legal].mean()),"value_distance":float(distance[-1]),
            f"digit_{selected[-1]}":1}


def digit_summary(counts,n):
    """Use one denominator for rates. Keep the outcome histogram as raw counts."""
    values = [counts[f"digit_{k}"] for k in range(9)]
    if not n or sum(values)!=n:
        raise ValueError("Missing or repeated outcome digit")
    return {"values":values,"distinct":counts["digit_levels"]/n,
            **{k:counts[k]/n for k in ("constant","rating_ties","visit_ties","action_distance","value_distance")}}
