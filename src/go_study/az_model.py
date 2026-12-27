"""AlphaZero leaf evaluation with the released language vocabulary and trainable LoRA.

The two branches are evaluated in the same decoder after a naturally completed
public explanation. No word, punctuation or token budget determines the end.
"""
import time
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .az_sampling import Sampler
from .az_tokens import Codec, point, scores
from .calibration import development
from .decode_memory import batches, checkpoint_training
from .decode_session import Replay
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
            or r["reason"] != codec.decode(r["tokens"][:-1]) or r["stop"] != codec.validate(r["tokens"])):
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
        if spec != specification() or CFG["optimizer"]!="AdamW" or spec.job.update!="lora":
            raise ValueError("Primary run differs from the declared configuration")
        self.job, self.size, self.device, self.log = spec.job, spec.size, torch.device(device), log
        self.graphs = self.policy = self.value = None
        self.codec = Codec()
        self.text = load_decoder(self.job, self.device, log)
        checkpoint_training(self.text)
        if not self.text.config.tie_word_embeddings or any(".lora_" not in k for k in self.learnable()):
            raise ValueError("Require the original tied LM and only LoRA updates")
        if not any(".lora_B." in k for k in self.learnable()) or any(
                p.detach().count_nonzero().item() for k,p in self.learnable().items() if ".lora_B." in k):
            raise ValueError("Initial adapter must contribute exactly zero")
        self.moves = torch.tensor(self.codec.moves,device=self.device)
        self.outcomes = torch.tensor(self.codec.outcomes,device=self.device)
        if self.text.config.eos_token_id!=self.codec.ends[1]:
            raise ValueError("Decoder and tokenizer disagree on end-of-text")
        self.memo = {}
        self.answers = None
        self.replay = Replay.measured(log,self.device)
        self.eval()
        log.emit("loading", stage="ready", output=self.job.output, start=self.job.start,
                 parameters=sum(p.numel() for p in self.parameters()), trainable_names=list(self.learnable()),
                 trainable=sum(p.numel() for p in self.learnable().values()),
                 move_tokens=self.codec.moves, outcome_tokens=self.codec.outcomes, backend=str(self.device),
                 decoder_widths=sorted(self.replay.enabled),decoder=self.replay.mode)

    def enable_recovery(self,folder):
        """Use a separate local store per immutable actor. The independent reload test bypasses it."""
        from .decode_recovery import Answers

        self.answers = Answers(folder,self.weights(),self.job.seed,self.codec)

    def restore(self, weights, export=False):
        self.answers = None
        self.replay.clear()
        self.memo.clear()
        super().restore(weights,export)

    def update(self, examples, optimizer, micro):
        self.answers = None
        self.replay.clear()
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

    def _generate(self, rows, *, on_end=None):
        """Generate to EOS independently for each row, even across many sentences.

        Left padding and explicit positions follow https://huggingface.co/docs/transformers/en/llm_tutorial
        and Qwen3_5TextModel.forward. Cached decoding extends the mask one column at a time.
        """
        pad, ends = self.codec.tok.pad_token_id, self.codec.ends
        sampler = Sampler(rows,self.job.seed)
        width = max(map(len,rows))
        x = torch.tensor([[pad]*(width-len(row))+row for row in rows],device=self.device)
        mask = torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in rows],device=self.device)
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        cache, result = None, [[] for _ in rows]
        active = list(range(len(rows)))
        next_log = time.monotonic()+2
        while True:
            # Failing a request is preferable to treating an incomplete explanation as a valid target.
            if mask.shape[1]>=self.text.config.max_position_embeddings:
                raise RuntimeError("Qwen exhausted its context before EOS. No partial reason accepted.")
            if cache is None or not hasattr(self,"replay"):
                out = self.text(input_ids=x,attention_mask=mask,position_ids=positions,cache=cache,use_cache=True)
                h,cache = out.last_hidden_state,out.cache
                del out
            else:
                # The cache grows normally on either path. Replay affects only one-token decoding.
                h,cache = self.replay.step(self.text,x,mask,positions,cache,first=mask.shape[1]==width+1)
            # Only the explanation is sampled. Both AlphaZero readouts use the raw scores.
            token = sampler.draw(F.linear(h[:,-1],self.text.embed_tokens.weight))
            # Keep the association with the original prompt when earlier rows end.
            values = token.tolist()
            for row,t in zip(active,values,strict=True):
                result[row].append(t)
                if t in ends and on_end:
                    on_end(row,result[row])
            keep = [i for i,t in enumerate(values) if t not in ends]
            if not keep:
                return result
            if time.monotonic()>=next_log:
                self.log.emit("explaining",tokens=result,reasons=[self.codec.decode(r) for r in result])
                # Consecutive dynamic KV lengths can leave free allocator blocks unusable on Windows.
                if x.is_cuda and torch.cuda.memory_reserved()-torch.cuda.memory_allocated()>1024**3:
                    torch.cuda.empty_cache()
                next_log = time.monotonic()+2
            if len(keep)!=len(active):
                # Use the library's beam-order operation for both recurrent layers and KV pairs.
                # https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/cache_utils.py#L2112-L2115
                if hasattr(self,"replay"):
                    self.replay.compact()
                index = torch.tensor(keep,device=self.device)
                cache.reorder_cache(index)
                mask = mask.index_select(0,index)
                positions = positions.index_select(0,index)
                token = token.index_select(0,index)
                sampler.select(keep)
                active = [active[i] for i in keep]
            x = token[:,None]
            mask = torch.cat((mask,torch.ones_like(x)),dim=1)
            positions = positions[:,-1:]+1

    def _fresh(self, prompts):
        """Batch variable-length prompts. Reuse an answer only under the same frozen weights."""
        if not prompts:
            return
        # A previous interruption can leave a strict subset of complete responses.
        store = self.answers
        ready = {q:r for q in prompts if store and (r:=store.read(q)) is not None}
        pending = [q for q in prompts if q not in ready]
        if ready:
            self.log.emit("recovered_text",prompts=list(ready),tokens=list(ready.values()),
                          reasons=[self.codec.decode(t[:-1]) for t in ready.values()])
        if pending:
            def save(i,tokens):
                store.save(pending[i],tokens)
            self.log.emit("reason_prompts",prompts=pending)
            reasons = self._generate([self.codec.ids(q) for q in pending],on_end=save if store else None)
            ready.update(zip(pending,reasons,strict=True))
        items = [{"prompt":q,"tokens":ready[q]} for q in prompts]
        suffix = max(map(len,self.codec.suffixes))
        def size(item):
            return len(self.codec.ids(item["prompt"]))+len(item["tokens"])-1+suffix
        # A long answer should not force every other position to allocate equally long padding.
        for group in batches(items,size=size):
            self._read(group)

    def _read(self,items):
        """Score every answer in full and associate it with the original prompt."""
        logits, values = self(*self.inputs(items))
        for item,row,prob,v in zip(items,logits.tolist(),self.latest_wdl.tolist(),values.tolist(),strict=True):
            reason = item["tokens"]
            self.memo[item["prompt"]] = {**item,"reason":self.codec.decode(reason[:-1]),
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
