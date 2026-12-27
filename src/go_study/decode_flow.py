"""Natural end-of-message generation with optional admission between decoding steps.

Yu et al., OSDI 2022, sections 3–4. Adapt iteration-level scheduling to one GPU
and a hybrid model, keeping ordinary left-padded attention instead of custom kernels.
https://www.usenix.org/conference/osdi22/presentation/yu
"""
import time

import torch
from torch.nn.functional import linear

from .az_sampling import Sampler
from .decode_join import combine, pad_inputs


class Active:
    """A row has a prompt, emitted tokens, one pending token and cache up to that token."""

    def __init__(self,actor,keys,rows,finish):
        self.actor,self.keys,self.finish = actor,list(keys),finish
        if not rows or len(set(keys))!=len(rows) or len(keys)!=len(rows):
            raise ValueError("A live prompt must have exactly one request")
        self.tokens = [[] for _ in rows]
        self.sampler = Sampler(rows,actor.job.seed)
        x,self.mask,positions = pad_inputs(rows,actor.codec.tok.pad_token_id,actor.device)
        self.rebind = True
        self.cache = None
        self._step(x,positions)

    def advance(self):
        """Continue all live rows once. Each logical token position excludes any padding."""
        self.mask = torch.cat((self.mask,torch.ones_like(self.x)),1)
        self._step(self.x,self.position)

    def _step(self,x,positions):
        """One prefill or decode step, followed by the same draw and natural completion test."""
        m = self.actor
        if self.mask.shape[1]>=m.text.config.max_position_embeddings:
            raise RuntimeError("Qwen exhausted its context before EOS. No partial reason accepted.")
        if self.cache is None or not hasattr(m,"replay"):
            out = m.text(input_ids=x,attention_mask=self.mask,position_ids=positions,cache=self.cache,use_cache=True)
            h,self.cache = out.last_hidden_state,out.cache
        else:
            h,self.cache = m.replay.step(m.text,x,self.mask,positions,self.cache,first=self.rebind)
            self.rebind = False
        token = self.sampler.draw(linear(h[:,-1],m.text.embed_tokens.weight))
        self.x,self.position = token[:,None],positions[:,-1:]+1
        keep = []
        for i,t in enumerate(token.tolist()):
            self.tokens[i].append(t)
            if t in m.codec.ends:
                self.finish(self.keys[i],self.tokens[i])
            else:
                keep.append(i)
        if not keep:
            self.keys,self.tokens,self.cache = [],[],None
        elif len(keep)!=len(self.keys):
            self._select(keep)

    def _select(self,keep):
        """Use Transformers' beam selection on all recurrent states, keys and values."""
        if hasattr(self.actor,"replay"):
            self.actor.replay.compact()
        index = torch.tensor(keep,device=self.x.device)
        self.cache.reorder_cache(index)
        self.mask,self.position,self.x = (x.index_select(0,index) for x in (self.mask,self.position,self.x))
        self.sampler.select(keep)
        self.keys = [self.keys[i] for i in keep]
        self.tokens = [self.tokens[i] for i in keep]
        self.rebind = True

    def admit(self,other):
        """Join only independent requests of the same frozen player."""
        if self.actor is not other.actor or not self.keys or set(self.keys).intersection(other.keys):
            raise ValueError("Incompatible or duplicated prompts")
        if not other.keys:
            return
        self.cache,self.mask = combine(self.cache,self.mask,other.cache,other.mask)
        self.x = torch.cat((self.x,other.x))
        self.position = torch.cat((self.position,other.position))
        self.sampler.extend(other.sampler)
        self.keys.extend(other.keys)
        self.tokens.extend(other.tokens)
        self.rebind = True

    def emit(self,prompts):
        """Keep prompt labels aligned with the actual unfinished rows in the dashboard."""
        self.actor.log.emit("explaining",prompts=prompts,tokens=self.tokens,
                            reasons=[self.actor.codec.decode(r) for r in self.tokens])
        if self.x.is_cuda and torch.cuda.memory_reserved()-torch.cuda.memory_allocated()>1024**3:
            torch.cuda.empty_cache()


class Queue:
    """Keep one leaf per tree. A completed prompt may unblock several identical requests."""

    def __init__(self,actor):
        self.actor,self.batch = actor,None
        self.complete = {}
        self.fresh = 0
        self.next_log = time.monotonic()+2

    def idle(self):
        return not self.complete and (self.batch is None or not self.batch.keys)

    def _finish(self,prompt,answer):
        """Save each complete natural answer before waiting on any other game."""
        if self.actor.answers:
            self.actor.answers.save(prompt,answer)
        self.complete[prompt] = answer

    def _admit(self,questions):
        actor = self.actor
        rows = [actor.codec.ids(q) for q in questions]
        actor.log.emit("reason_prompts",prompts=questions)
        fresh = Active(actor,questions,rows,self._finish)
        if self.batch is None or not self.batch.keys:
            self.batch = fresh
        else:
            self.batch.admit(fresh)
        if self.batch.keys:
            self.batch.emit(self.batch.keys)

    def ready(self,pending):
        """Run to a small group of completions, leaving all other generations intact."""
        actor = self.actor
        prompts = {i:actor.codec.prefix(s) for i,s in pending.items()}
        active = set(self.batch.keys) if self.batch else set()
        if not active.issubset(prompts.values()):
            raise ValueError("Active answer has no waiting tree")
        keys = [q for q in dict.fromkeys(prompts.values()) if q not in actor.memo and q not in active]
        ready = {q:t for q in keys if actor.answers and (t:=actor.answers.read(q)) is not None}
        self.fresh = len(ready)
        if ready:
            actor.log.emit("recovered_text",prompts=list(ready),tokens=list(ready.values()),
                           reasons=[actor.codec.decode(t[:-1]) for t in ready.values()])
            actor.score_answers(ready)
        # Deliver memoized results first, allowing the next wave to include their successors.
        immediate = [i for i,q in prompts.items() if q in actor.memo]
        if immediate:
            return immediate
        # Avoid multiplying a very long history by a new batch. This defers new work only.
        if keys and (not active or self.batch.mask.shape[1]*(len(active)+len(keys))<=65536):
            self._admit(keys)
        # Group a few new prompt prefills and readouts. Even the longest answer stays live.
        target = max(1,(len(self.batch.keys)+len(self.complete)+3)//4)
        while self.batch.keys and len(self.complete)<target:
            self.batch.advance()
            if self.batch.keys and time.monotonic()>=self.next_log:
                self.batch.emit(self.batch.keys)
                self.next_log = time.monotonic()+2
        if not self.complete:
            raise RuntimeError("Queue failed to produce a complete answer")
        actor.score_answers(self.complete)
        self.fresh = len(self.complete)
        self.complete.clear()
        return [i for i,q in prompts.items() if q in actor.memo]
