"""Text-only Qwen, dedicated and tied output heads, and matched adapter initialization.

Read the raw text weights with a strict key check. Only the pinned decoder implementation
is used, never checkpoint-provided Python. See reports/standardized-methods-review.md.
"""
import json
from contextlib import nullcontext

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from .encoding import BoardCodec, snapshot
from .learning import loss_terms, project_rows
from .records import atomic
from .registry import DESIGN, stable_seed

TRAIN = DESIGN["training"]


def load_decoder(job, device, log):
    """Match Qwen3_5TextModel strictly and avoid constructing the visual encoder or vocabulary head."""
    from transformers.initialization import no_init_weights
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    folder = snapshot(job.start)
    raw = json.loads((folder/"config.json").read_text(encoding="utf-8"))["text_config"]
    config = Qwen3_5TextConfig(**raw)
    config.use_cache = False
    config._attn_implementation = "sdpa"
    torch.manual_seed(stable_seed(job.seed, "backbone"))
    log.emit("loading", stage="text architecture", start=job.start)
    random_start = job.start == "random"
    with nullcontext() if random_start else no_init_weights():
        text = Qwen3_5TextModel(config)
    if not random_start:
        # Use the model index to ensure nothing under the decoder prefix was silently skipped.
        prefix = "model.language_model."
        index = json.loads((folder/"model.safetensors.index.json").read_text())["weight_map"]
        files = sorted({v for k, v in index.items() if k.startswith(prefix)})
        weights = {}
        for file in files:
            log.emit("loading", stage="text weights", file=file)
            with safe_open(folder/file, framework="pt", device="cpu") as source:
                weights.update({k[len(prefix):]: source.get_tensor(k) for k in source.keys()  # noqa: SIM118 - safetensors.safe_open uses keys()
                                if k.startswith(prefix)})
        text.load_state_dict(weights, strict=True, assign=True)
        del weights
    # Keep rotary frequencies in float32 even when storing the trainable text weights in bfloat16.
    for p in text.parameters():
        p.data = p.data.to(dtype=torch.bfloat16)
    text.requires_grad_(job.update == "full")
    if job.update == "lora":
        from peft import LoraConfig, inject_adapter_in_model

        torch.manual_seed(stable_seed(job.seed, "adapter"))
        spec = LoraConfig(r=TRAIN["rank"], lora_alpha=TRAIN["alpha"], target_modules=TRAIN["targets"],
                          lora_dropout=TRAIN["dropout"], bias="none", use_rslora=False)
        # https://huggingface.co/docs/peft/developer_guides/low_level_api
        text = inject_adapter_in_model(spec, text)
        trainable = {name: p for name, p in text.named_parameters() if p.requires_grad}
        if (len(trainable) != 60 or any(".lora_" not in k for k in trainable)
                or sum(p.numel() for p in trainable.values()) != 1_351_680):
            raise ValueError(f"Adapter contract changed: {list(trainable)}")
        for p in trainable.values():
            p.data = p.data.float()
    if job.update != "full" and text.embed_tokens.weight.requires_grad:
        raise ValueError("Tied vocabulary must stay frozen")
    if job.update == "full":
        text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return text.to(device)


def new_head(width, count, seed, label):
    """Separate initialization streams keep value weights identical across both interfaces."""
    torch.manual_seed(stable_seed(seed, label))
    head = nn.Linear(width, count, dtype=torch.float32)
    nn.init.normal_(head.weight, std=0.001)
    nn.init.zeros_(head.bias)
    return head


class Player(nn.Module):
    """One differentiable player. The caller owns collection, selection and optimizer state."""

    def __init__(self, job, size, log, device="cuda"):
        super().__init__()
        self.job, self.size, self.log = job, size, log
        self.graphs = None
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The study backend requires bfloat16 CUDA. Use the scripted check on CPU.")
        self.codec = BoardCodec(size)
        self.text = load_decoder(job, self.device, log)
        width = self.text.config.hidden_size
        self.value = new_head(width, 1, job.seed, "value").to(self.device)
        self.policy = (new_head(width, size*size+1, job.seed, "policy").to(self.device)
                       if job.output == "head" else None)
        self.register_buffer("token_ids", torch.tensor(self.codec.ids, device=self.device), persistent=False)
        self.eval()
        log.emit("loading", stage="ready", output=job.output, start=job.start,
                 parameters=sum(p.numel() for p in self.parameters()),
                 trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                 trainable_names=list(self.learnable()), backend=str(self.device))

    def learnable(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def forward(self, tokens, last):
        """Read only the last real token. Causality prevents later padding affecting it."""
        hidden = self.text(input_ids=tokens, use_cache=False).last_hidden_state
        h = hidden[torch.arange(tokens.shape[0], device=tokens.device), last].float()
        logits = (self.policy(h) if self.policy is not None
                  else project_rows(h, self.text.embed_tokens.weight, self.token_ids))
        return logits, self.value(h).squeeze(-1).tanh()

    def inputs(self, prompts):
        ids, last = self.codec.encode(prompts)
        return torch.tensor(ids, device=self.device), torch.tensor(last, device=self.device)

    def new_graphs(self,limit):
        """Accelerate only the ordinary board width. The empty board can have a shorter header."""
        from .actor_graphs import Graphs
        from .go import State

        width = len(self.codec.encode([State(self.size).play(0).prompt])[0][0])
        return Graphs(width,limit)

    @torch.no_grad()
    def predict(self, states):
        """Record every real prompt and output, including any graph warmup and reference pass."""
        if self.training:
            self.eval()
        prompts = [s.prompt for s in states]
        inputs = self.inputs(prompts)

        def report(output,role):
            logits, values = output
            scores, v = logits.float().cpu().numpy(), values.float().cpu().numpy()
            self.log.emit("prediction",prompts=prompts,logits=scores.tolist(),values=v.tolist(),role=role)
            return scores,v

        scores = self(*inputs) if self.graphs is None else self.graphs.forward(self,inputs,report)
        return report(scores,"actor")

    def optimizer(self, offload=False):
        """Match optimizer groups. Full updates start with 8-bit moments to fit device memory."""
        groups = []
        for label, rate in [("text", TRAIN["full_lr"] if self.job.update == "full" else TRAIN["adapter_lr"]),
                            ("heads", TRAIN["heads_lr"])]:
            weights = [p for k, p in self.learnable().items() if k.startswith("text.") == (label == "text")]
            if weights:
                groups.append({"name": label, "params": weights, "lr": rate})
        kwargs = {"betas":tuple(TRAIN["adam_betas"]),"eps":TRAIN["epsilon"],"weight_decay":TRAIN["weight_decay"]}
        if self.job.update == "full":
            from bitsandbytes.optim import AdamW8bit, PagedAdamW8bit

            return (PagedAdamW8bit if offload else AdamW8bit)(groups, **kwargs)
        # PyTorch AdamW scales weights separately from the moments. Language actors have only text LoRA.
        # https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html
        return torch.optim.AdamW(groups, **kwargs)

    def microbatches(self, examples, micro):
        """Keep the original order and accumulation schedule for fixed-width players."""
        for start in range(0,len(examples),micro):
            yield examples[start:start+micro]

    def update(self, examples, optimizer, micro):
        """Accumulate the mean objective over exactly one effective batch, including a short last slice."""
        self.train()
        optimizer.zero_grad(set_to_none=True)
        aggregate = {}
        for subset in self.microbatches(examples,micro):
            # One supervised outcome and policy per position, regardless of the English length.
            # https://huggingface.co/docs/accelerate/en/usage_guides/gradient_accumulation
            weight = len(subset)/len(examples)
            prompts = [row["prompt"] for row in subset]
            logits, values = self(*self.inputs(prompts))
            labels = [torch.as_tensor(np.asarray([s[k] for s in subset]), device=self.device, dtype=dtype)
                      for k, dtype in (("legal", torch.bool), ("target", torch.float32), ("outcome", torch.float32))]
            terms = loss_terms(logits, values, *labels)
            (terms["loss"] * weight).backward()
            for key, tensor in terms.items():
                aggregate[key] = aggregate.get(key, 0.) + tensor.detach()*weight
            self.log.emit("train_batch", prompts=prompts, logits=logits.detach().cpu().tolist(),
                          values=values.detach().cpu().tolist(), examples=[s["id"] for s in subset],
                          **(self.output_fields() if self.job.arm=="N" else {}))
        params = self.learnable()
        if any(p.grad is None for p in params.values()):
            raise RuntimeError("A trainable parameter has no gradient")
        for name in ("policy", "value"):
            head = getattr(self, name)
            if head is not None:
                aggregate[name+"_grad"] = head.weight.grad.norm()
        # The primary AlphaZero optimizer checks finite gradients without clipping them.
        limit = float("inf") if self.job.output=="language" else TRAIN["grad_norm"]
        aggregate["grad_norm"] = nn.utils.clip_grad_norm_(list(params.values()), limit,
                                                         error_if_nonfinite=True)
        optimizer.step()
        if self.graphs is not None:
            self.graphs.changed()
        optimizer.zero_grad(set_to_none=True)
        self.eval()
        return {name: float(t) for name, t in aggregate.items()}

    def weights(self, export=False):
        """Store only changed tensors, except a random start needs its exact frozen backbone too."""
        full = export and self.job.start == "random"
        return {k: p.detach().cpu().contiguous() for k, p in self.named_parameters()
                if p.requires_grad or full}

    def restore(self, weights, export=False):
        """Reject missing trainable tensors or any attempt to overwrite a frozen released parameter."""
        params = dict(self.named_parameters()) if export and self.job.start == "random" else self.learnable()
        if set(weights) != set(params):
            raise ValueError("Checkpoint parameters do not match this job")
        with torch.no_grad():
            for key, target in params.items():
                source = weights[key]
                if source.shape != target.shape or source.dtype != target.dtype:
                    raise ValueError(f"Incompatible tensor {key}")
                target.copy_(source)
        if self.graphs is not None:
            self.graphs.changed()
        self.eval()

    def export(self, file):
        """Safetensors format keeps published data separate from local optimizer state."""
        with atomic(file) as tmp:
            save_file(self.weights(export=True), tmp)

    def reload(self, file):
        self.restore(load_file(file, device="cpu"), export=True)
