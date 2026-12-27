"""Check recorded Gumbel AlphaZero roots without executing the search or a model.

Mctx at 6c8e6b744fd87d4b1f478cee37284da5ff17c698, policies.py lines 199–211
and qtransforms.py lines 113–177. See reports/standardized-methods-review.md.
"""
import math

import numpy as np
from scipy.special import softmax

from .registry import DESIGN

CFG = DESIGN["search"]


def verify(action,d,trials,seed):
    """Check the candidate set, last recommendation, and dense target from stored root data."""
    legal = np.asarray(d["legal"])
    p,v,q,t = (np.asarray(d[k]) for k in ("policy","visits","q","target"))
    if (p.ndim!=1 or any(x.shape!=p.shape or not np.isfinite(x).all() for x in (p,v,q,t))
            or not -1<=d["value"]<=1 or not np.issubdtype(v.dtype,np.integer) or (v<0).any()
            or v.sum()!=trials or not np.isclose(p.sum(),1.) or not np.isclose(t.sum(),1.)
            or not np.array_equal(legal,np.flatnonzero(p>0)) or (p<0).any() or (t<0).any()
            or np.any(t[p==0]) or np.any(v[p==0]) or (abs(q)>1).any() or np.any(q[v==0])):
        raise ValueError("Malformed Gumbel root")
    # log p differs from the original legal logits only by a shared additive constant.
    logp = np.log(p[legal])
    noise = np.random.default_rng(seed).gumbel(size=len(legal))
    m = min(trials,len(legal),CFG["gumbel_candidates"])
    selected = legal[np.argsort(-(logp+noise))[:m]]
    if set(selected)!=set(np.flatnonzero(v)):
        raise ValueError("Candidates differ from sampling without replacement")
    # Recompute the prior-weighted mean independently of search.Node.completed.
    weights = [max(p[i],np.finfo(np.float32).tiny) for i in selected]
    weighted = math.fsum(w*q[i] for i,w in zip(selected,weights,strict=True))/math.fsum(weights)
    mixed = (d["value"]+trials*weighted)/(trials+1)
    complete = np.where(v[legal]>0,q[legal],mixed)
    factor = (CFG["gumbel_visit"]+max(v))*CFG["gumbel_scale"]
    scores = logp + factor*(complete-complete.min())/max(np.ptp(complete),1e-8)
    if not np.allclose(t[legal],softmax(scores),rtol=1e-7,atol=1e-9):
        raise ValueError("Gumbel training target differs from the improved policy")
    # Acting keeps Gumbel noise and filters for maximum visits. Training does neither.
    eligible = np.where(v[legal]==max(v),scores+noise,-np.inf)
    if action!=legal[eligible.argmax()]:
        raise ValueError("Gumbel move differs from final recommendation")
    return m
