"""Advance one AlphaZero tree per game as soon as its current leaf is available.

The coroutine only yields states requiring inference. No speculative evaluation or
virtual loss within a tree. The scheduling motivation is Yu et al., OSDI 2022 §3.
https://www.usenix.org/conference/osdi22/presentation/yu
"""
from .az_search import AlphaTree
from .search import expand


def turn(state,seed,train,trials):
    """Reuse the normal tree, terminal backup and decision in their original serial order."""
    root = yield state
    tree = AlphaTree(root,seed,train,trials)
    for _ in range(trials):
        request = tree.descend()
        if request is not None:
            leaf,node = request
            child = yield leaf
            tree.complete(node,child)
    return tree.decide()


def drive(states,predict,ready,seeds,train,trials):
    """Predict only completed rows. Move choices return in input order for atomic ply saves."""
    tasks = [turn(state,seed,train,trials) for state,seed in zip(states,seeds,strict=True)]
    pending = {i:next(task) for i,task in enumerate(tasks)}
    result = [None]*len(tasks)
    while pending:
        indices = ready(pending)
        if not indices or len(set(indices))!=len(indices) or not set(indices)<=pending.keys():
            raise ValueError("Missing or repeated tree identifier")
        nodes = expand([pending[i] for i in indices],predict)
        for i,node in zip(indices,nodes,strict=True):
            try:
                pending[i] = tasks[i].send(node)
            except StopIteration as done:
                result[i] = done.value
                del pending[i]
    return result
