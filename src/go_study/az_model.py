"""AlphaZero leaf evaluation with the released language vocabulary and trainable LoRA.

The two branches are evaluated in the same decoder after a naturally completed
public explanation. No word, punctuation or token budget determines the end.
"""
import time
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .az_numbers import DigitCodec, hard_scores
from .az_tokens import Codec, point, scores
from .calibration import development
from .decode_flow import Active, Queue
from .decode_memory import batches, branch_length, checkpoint_training
from .decode_session import Replay
from .learning import project_rows
from .model import Player, load_decoder
from .search import softmax
from .training import Spec
from .verbal import CFG, DIGIT_RUN, NAME, settings


def codec_for(run):
    """Both players ask the same English question. The second emits literal rating tokens."""
    return DigitCodec() if settings(run)["run"]==DIGIT_RUN else Codec()


def specification(run=NAME):
    """Keep weights, seed, board, search and optimizer fixed across language interfaces."""
    job = replace(development("post","A",1,"language"), run_id=run, arm=settings(run).get("arm","L"),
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
    if isinstance(codec,DigitCodec):
        ratings,value = codec.parse(r)
        if not np.array_equal(logits,ratings) or value!=d["value"] or "wdl" in r:
            raise ValueError("Search inputs differ from literal digits")
    else:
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
        if spec != specification(spec.job.run_id) or CFG["optimizer"]!="AdamW" or spec.job.update!="lora":
            raise ValueError("Primary run differs from the declared configuration")
        self.job, self.size, self.device, self.log = spec.job, spec.size, torch.device(device), log
        self.graphs = self.policy = self.value = None
        self.codec = codec_for(self.job.run_id)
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
        self.stream = self.replay.mode=="bank"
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

    def microbatches(self, examples, micro):
        """Avoid replicating a long answer as padding. Never change which examples enter AdamW."""
        for group in super().microbatches(examples,micro):
            yield from batches(group,size=lambda row:branch_length(self.codec,row["prompt"]))

    def inputs(self, prompts):
        """Right pad the continuations. Causality isolates all positions before padding."""
        pairs = [row for q in prompts for row in self.codec.branches(q["prompt"],q["tokens"])]
        width = max(map(len,pairs))
        ids = [row + [self.codec.tok.pad_token_id]*(width-len(row)) for row in pairs]
        if isinstance(self.codec,DigitCodec):
            # Each selected hidden state precedes one written digit. All positions share the same prefix.
            length = len(self.codec.suffixes[0])
            last = [[len(row)-length+k for k in self.codec.offsets] for row in pairs]
        else:
            last = [len(row)-1 for row in pairs]
        return torch.tensor(ids,device=self.device), torch.tensor(last,device=self.device)

    def forward(self, tokens, last):
        """Read the hidden state at each cue, with gradients through the shared reason."""
        h = self.text(input_ids=tokens,use_cache=False).last_hidden_state
        batch = torch.arange(len(tokens),device=tokens.device)
        if isinstance(self.codec,DigitCodec):
            raw = project_rows(h[batch[:,None],last],self.text.embed_tokens.weight,self.outcomes)
            self.latest_digit_logits = raw.detach()
            return hard_scores(raw)
        final = h[batch,last]
        logits,v,wdl = scores(final,self.text.embed_tokens.weight,self.moves,self.outcomes)
        self.latest_wdl = wdl.detach()
        return logits,v

    def _generate(self,rows,*,on_end=None):
        """Generate the whole batch to natural EOS for standalone calls and recovery."""
        answers = [None]*len(rows)
        def finish(key,tokens):
            answers[key] = tokens
            if on_end:
                on_end(key,tokens)
        work = Active(self,list(range(len(rows))),rows,finish)
        next_log = time.monotonic()+2
        while work.keys:
            work.advance()
            if work.keys and time.monotonic()>=next_log:
                work.emit([self.codec.decode(rows[i]) for i in work.keys])
                next_log = time.monotonic()+2
        return answers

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
        LanguagePlayer.score_answers(self,{q:ready[q] for q in prompts})

    def score_answers(self,ready):
        """Apply the very same two vocabulary queries to any group of complete answers."""
        items = [{"prompt":q,"tokens":tokens} for q,tokens in ready.items()]
        # Use the same grouping estimate for inference and gradient accumulation.
        for group in batches(items,size=lambda q:branch_length(self.codec,q)):
            self._read(group)

    def output_fields(self):
        """Retain the predictions at all actual cue positions in training and interventions."""
        if isinstance(self.codec,DigitCodec):
            rows = [self.codec.emit(raw) for raw in self.latest_digit_logits.tolist()]
            return {k:[r[k] for r in rows] for k in ("digits","digit_tokens","digit_logits")}
        return {"wdl":self.latest_wdl.tolist()}

    def _read(self,items):
        """Score every answer in full and associate it with the original prompt."""
        logits, values = self(*self.inputs(items))
        if isinstance(self.codec,DigitCodec):
            outputs = [self.codec.emit(raw) for raw in self.latest_digit_logits.tolist()]
        else:
            outputs = [{"wdl":p} for p in self.latest_wdl.tolist()]
        for item,row,output,v in zip(items,logits.tolist(),outputs,values.tolist(),strict=True):
            reason = item["tokens"]
            if isinstance(self.codec,DigitCodec):
                ratings,parsed = self.codec.parse(output)
                if ratings!=row or parsed!=v:
                    raise ValueError("Hard forward and parsed tokens disagree")
                row,v = ratings,parsed
            self.memo[item["prompt"]] = {**item,"reason":self.codec.decode(reason[:-1]),
                                         "stop":self.codec.validate(reason),
                                         "logits":row,"value":v,**output}

    @torch.inference_mode()
    def predict(self, states):
        """Log each network request and both outputs, including cache hits."""
        self.eval()
        prompts = [self.codec.prefix(s) for s in states]
        if len(self.memo)>16384:
            self.memo.clear()
        missing = list(dict.fromkeys(q for q in prompts if q not in self.memo))
        self._fresh(missing)
        return self.predictions(states,len(missing))

    @torch.inference_mode()
    def search_batch(self,states,seeds,train,trials):
        """Advance independent trees without ever looking ahead inside one of them."""
        from .tree_queue import drive

        self.eval()
        if len(self.memo)>16384:
            self.memo.clear()
        queue = Queue(self)
        def completed(batch):
            return self.predictions(batch,queue.fresh)
        decisions = drive(states,completed,queue.ready,seeds,train,trials)
        if not queue.idle():
            raise ValueError("Unconsumed network responses")
        return decisions

    def predictions(self,states,fresh):
        """Only requests already scored can be sent to a tree."""
        prompts = [self.codec.prefix(s) for s in states]
        rows = [self.memo[q] for q in prompts]
        logits = np.asarray([r["logits"] for r in rows])
        values = np.asarray([r["value"] for r in rows])
        if isinstance(self.codec,DigitCodec):
            cues = [self.codec.cue]
            output = {k:[r[k] for r in rows] for k in ("digits","digit_tokens","digit_logits")}
        else:
            cues = [CFG["move_suffix"],CFG["outcome_suffix"]]
            output = {"wdl":[r["wdl"] for r in rows]}
        self.log.emit("prediction",role="language",prompts=prompts,logits=logits.tolist(),
                      values=values.tolist(),**output,fresh=fresh,
                      reasons=[r["reason"] for r in rows],tokens=[r["tokens"] for r in rows],
                      stops=[r["stop"] for r in rows],cues=cues,
                      legal=[np.flatnonzero(s.legal).tolist() for s in states])
        return logits, values, rows
