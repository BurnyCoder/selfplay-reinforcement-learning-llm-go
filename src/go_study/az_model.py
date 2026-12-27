"""AlphaZero leaf evaluation with the released language vocabulary and trainable LoRA.

The two branches are evaluated in the same decoder. The grammar only constrains
the surface form of a public reason, never which ideas to express or how to play.
"""
from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .az_tokens import Codec, point, scores
from .calibration import development
from .model import Player, load_decoder
from .search import softmax
from .training import Spec
from .verbal import CFG, NAME


def specification():
    """A fresh development actor outside the numbered v1 matrix."""
    job = replace(development("post","A",1,"language"), run_id=NAME, arm="L",
                  output="language", search="alphazero")
    return Spec(job, CFG["size"], CFG["minimum_positions"], CFG["blocks"],
                CFG["parallel"], CFG["micro"], CFG["trials"])


def request(decision):
    """Only these two inputs are available to the learner. The actual action stays out."""
    r = decision["text"]
    return {"prompt":r["prompt"],"tokens":r["tokens"]}


def verify_decision(codec, state, d, move, trials, *, evaluation=False):
    """Check policy projection, action correspondence, scalar sign and visited supervision."""
    r = d["text"]
    if (r["prompt"] != codec.prefix(state) or r["move"] != " "+point(move)
            or r["reason"] != codec.decode(r["tokens"]) or r["stop"] != codec.validate(r["tokens"])):
        raise ValueError("Wrong language output, earlier board or selected move")
    p, visits = np.asarray(d["policy"]), np.asarray(d["visits"])
    legal, logits = state.legal, np.asarray(r["logits"],dtype=np.float64)
    wdl = np.asarray(r["wdl"],dtype=np.float64)
    if (wdl.shape!=(3,) or not np.isclose(wdl.sum(),1,atol=2e-6) or np.any(wdl<0)
            or not np.isclose(wdl[0]-wdl[2],d["value"],atol=1e-7)):
        raise ValueError("Inconsistent outcome tokens")
    if (d["legal"]!=np.flatnonzero(legal).tolist() or p.shape!=legal.shape or logits.shape!=p.shape
            or not np.isfinite(logits).all() or p[~legal].any()
            or not np.allclose(p[legal],softmax(logits[legal]),atol=1e-12,rtol=1e-10)):
        raise ValueError("Invalid vocabulary policy")
    if (visits.shape!=legal.shape or not np.issubdtype(visits.dtype,np.integer) or (visits<0).any()
            or visits[~legal].any() or visits.sum()!=trials or visits[move]<=0
            or (evaluation and visits[move]!=visits.max())
            or not np.array_equal(d["target"], visits/trials)):
        raise ValueError("Search budget, action or supervision changed")


class LanguagePlayer(Player):
    """Reuse the optimizer and safe exports without allocating any Go-specific heads."""

    def __init__(self, spec, log, device="cuda"):
        nn.Module.__init__(self)
        if spec != specification():
            raise ValueError("Primary run differs from the declared configuration")
        self.job, self.size, self.device, self.log = spec.job, spec.size, torch.device(device), log
        self.graphs = self.policy = self.value = None
        self.codec = Codec()
        self.text = load_decoder(self.job, self.device, log)
        if not self.text.config.tie_word_embeddings or any(".lora_" not in k for k in self.learnable()):
            raise ValueError("Require the original tied LM and only LoRA updates")
        if not any(".lora_B." in k for k in self.learnable()) or any(
                p.detach().count_nonzero().item() for k,p in self.learnable().items() if ".lora_B." in k):
            raise ValueError("Initial adapter must contribute exactly zero")
        self.moves = torch.tensor(self.codec.moves,device=self.device)
        self.outcomes = torch.tensor(self.codec.outcomes,device=self.device)
        self.masks = [torch.tensor(sorted(mask),device=self.device) for mask in self.codec.allowed]
        self.memo = {}
        self.eval()
        log.emit("loading", stage="ready", output=self.job.output, start=self.job.start,
                 parameters=sum(p.numel() for p in self.parameters()), trainable_names=list(self.learnable()),
                 trainable=sum(p.numel() for p in self.learnable().values()),
                 move_tokens=self.codec.moves, outcome_tokens=self.codec.outcomes, backend=str(self.device))

    def optimizer(self, offload=False):
        """Momentum SGD with coupled half-squared L2 on adapters, following the Go pseudocode."""
        if offload:
            raise ValueError("This actor keeps its momentum on the local device")
        return torch.optim.SGD(list(self.learnable().values()),lr=CFG["learning_rate"],
                               momentum=CFG["momentum"],weight_decay=CFG["weight_decay"])

    def restore(self, weights, export=False):
        self.memo.clear()
        super().restore(weights,export)

    def update(self, examples, optimizer, micro):
        self.memo.clear()
        return super().update(examples,optimizer,micro)

    def inputs(self, prompts):
        """Right pad the two forks. Causality isolates all positions before padding."""
        pairs = [row for q in prompts for row in self.codec.branches(q["prompt"],q["tokens"])]
        width = max(map(len,pairs))
        ids = [row + [self.codec.tok.pad_token_id]*(width-len(row)) for row in pairs]
        last = [len(row)-1 for row in pairs]
        return torch.tensor(ids,device=self.device), torch.tensor(last,device=self.device)

    def forward(self, tokens, last):
        """Read the hidden state at each cue, with gradients through the shared reason."""
        h = self.text(input_ids=tokens,use_cache=False).last_hidden_state
        final = h[torch.arange(len(tokens),device=tokens.device),last]
        logits,v,wdl = scores(final,self.text.embed_tokens.weight,self.moves,self.outcomes)
        self.latest_wdl = wdl.detach()
        return logits,v

    def _generate(self, rows):
        """Greedy constrained decoding with one independent cache per equal-length batch.

        https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py
        DynamicCache manages both full attention and recurrent layers. No padding in this pass.
        """
        x = torch.tensor(rows,device=self.device)
        cache, result = None, []
        for pos in range(CFG["reason_limit"]):
            out = self.text(input_ids=x,cache=cache,use_cache=True)
            cache = out.cache
            allowed = self.masks[0 if not pos else 1 if pos<CFG["reason_min"] else 2]
            # Project only the last position, then gather allowed rows in native token order.
            all_logits = F.linear(out.last_hidden_state[:,-1],self.text.embed_tokens.weight)
            token = allowed[all_logits.index_select(1,allowed).argmax(-1)]
            result.append(token)
            x = token[:,None]
        generated = torch.stack(result,dim=1).tolist()
        # Extra steps on finished rows are ignored, never used to predict either branch.
        stop = self.codec.period
        return [r[:r.index(stop)+1] if stop in r else r for r in generated]

    def _fresh(self, prompts):
        """Share only visible, unmasked predictions. Each tree applies its own superko mask."""
        groups = defaultdict(list)
        for q in prompts:
            groups[len(self.codec.ids(q))].append(q)
        for group in groups.values():
            reasons = self._generate([self.codec.ids(q) for q in group])
            items = [{"prompt":q,"tokens":r} for q,r in zip(group,reasons,strict=True)]
            logits, values = self(*self.inputs(items))
            for item,row,prob,v in zip(items,logits.tolist(),self.latest_wdl.tolist(),values.tolist(),strict=True):
                reason = item["tokens"]
                self.memo[item["prompt"]] = {**item,"reason":self.codec.decode(reason),
                                             "stop":self.codec.validate(reason),
                                             "logits":row,"wdl":prob,"value":v}

    @torch.inference_mode()
    def predict(self, states):
        """Log each network request and both outputs, including cache hits."""
        self.eval()
        prompts = [self.codec.prefix(s) for s in states]
        if len(self.memo)>16384:
            self.memo.clear()
        missing = list(dict.fromkeys(q for q in prompts if q not in self.memo))
        self._fresh(missing)
        rows = [self.memo[q] for q in prompts]
        logits = np.asarray([r["logits"] for r in rows])
        values = np.asarray([r["value"] for r in rows])
        self.log.emit("prediction",role="language",prompts=prompts,logits=logits.tolist(),
                      values=values.tolist(),wdl=[r["wdl"] for r in rows],fresh=len(missing),
                      reasons=[r["reason"] for r in rows],tokens=[r["tokens"] for r in rows],
                      stops=[r["stop"] for r in rows],cues=[CFG["move_suffix"],CFG["outcome_suffix"]],
                      legal=[np.flatnonzero(s.legal).tolist() for s in states])
        return logits, values, rows
