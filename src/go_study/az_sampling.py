"""Prompt-local categorical draws for uncapped public explanations.

Qwen3.5-0.8B non-thinking text defaults and the vLLM presence penalty.
See reports/standardized-methods-review.md for exact version and source links.
"""
import numpy as np
import torch

from .registry import stable_seed
from .verbal import CFG


class Sampler:
    """One reproducible stream per prompt. Search, policy and outcome use no draws from it."""

    def __init__(self, rows, seed):
        self.streams = [np.random.Generator(np.random.PCG64(stable_seed("explain",seed,ids))) for ids in rows]
        self.seen = None
        self.settings = CFG["sampling"]
        if (self.settings["temperature"]!=1 or self.settings["top_p"]!=1
                or self.settings["min_p"]!=0 or self.settings["repetition_penalty"]!=1):
            raise ValueError("This sampler implements only the registered Qwen text settings")

    def select(self,keep):
        """Remove only the completed prompts, preserving random streams and token history."""
        self.streams = [self.streams[i] for i in keep]
        self.seen = self.seen.index_select(0,torch.tensor(keep,device=self.seen.device))

    def extend(self,extra):
        """Decoder admission keeps independent streams, including their completed draws."""
        if self.settings!=extra.settings or self.seen is None or extra.seen is None:
            raise ValueError("Only active samplers with the same settings may be combined")
        self.streams.extend(extra.streams)
        self.seen = torch.cat((self.seen,extra.seen),dim=0)

    def distribution(self, logits):
        """Use presence, never frequency. Keep raw tied vocabulary scores for the two readouts."""
        if self.seen is None:
            self.seen = torch.zeros_like(logits,dtype=torch.bool)
        # https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/layers/utils/
        adjusted = logits.float() - self.settings["presence_penalty"] * self.seen
        # Stable ties are particularly important for BF16 and fixed-per-prompt sampling.
        top = self.settings["top_k"]
        values,ids = torch.sort(adjusted,dim=1,descending=True,stable=True)
        return values[:,:top].softmax(1),ids[:,:top]

    def observe(self, tokens):
        """A second occurrence leaves the same Boolean mask as the first."""
        self.seen.scatter_(1,tokens[:,None],True)

    def draw(self, logits):
        """Invert the categorical CDF. Each row has its own stream, including when a peer ends."""
        probabilities,ids = self.distribution(logits)
        u = torch.tensor([rng.random() for rng in self.streams],device=ids.device,dtype=torch.float64)
        # Exclude the last bin boundary so even a last-bit rounding error stays in support.
        j = (probabilities.double().cumsum(1)[:,:-1]<=u[:,None]).sum(1,keepdim=True)
        tokens = ids.gather(1,j).squeeze(1)
        self.observe(tokens)
        return tokens
