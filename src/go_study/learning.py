"""Legal-action policy and signed outcome losses. AlphaZero Eq. 1, arxiv.org/abs/1712.01815."""
import torch
from torch.nn import functional as F


def project_rows(hidden, vocab, token_ids):
    """Reuse tied vocabulary rows without allocating a dense vocabulary prediction per board."""
    return F.linear(hidden.float(), vocab.index_select(0, token_ids).float())


def loss_terms(logits, value, legal, policy, outcome):
    """Cross-entropy plus squared error, with no gradients through illegal actions or labels."""
    if policy.shape != logits.shape or policy.shape != legal.shape or value.shape != outcome.shape:
        raise ValueError("Label shape mismatch")
    if legal.dtype != torch.bool or policy.requires_grad or outcome.requires_grad:
        raise ValueError("Bad mask or differentiable labels")
    valid = (torch.isfinite(policy).all() & (policy >= 0).all() & (policy * ~legal == 0).all()
             & ((policy.sum(-1)-1).abs() < 1e-5).all() & (outcome.abs() <= 1).all())
    if not valid.item():
        raise ValueError("Invalid training targets")
    # Use finite floor and reset log probabilities on masked entries to avoid 0 times infinity.
    legal_logits = logits.float().masked_fill(~legal, torch.finfo(torch.float32).min)
    logp = F.log_softmax(legal_logits, dim=-1).masked_fill(~legal, 0)
    ce = -(policy * logp).sum(-1).mean()
    mse = F.mse_loss(value.float(), outcome.float())
    entropy = -torch.special.xlogy(policy, policy).sum(-1).mean()
    actor_entropy = -(logp.exp()*logp).sum(-1).mean()
    agreement = (legal_logits.argmax(-1) == policy.argmax(-1)).float().mean()
    return {"loss": ce+mse, "policy": ce, "value_mse": mse, "kl": ce-entropy,
            "entropy": actor_entropy, "target_entropy": entropy, "top1": agreement}
