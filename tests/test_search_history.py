"""Regression suggested by the chess search-history errors in reports/reviews/25-chess-history.md.

Tromp-Taylor rules 6–7 distinguish a pass from any placement that recreates a
previous coloring. The same prompt can therefore need different action masks.
"""
import numpy as np
import pytest

from go_study.go import action, replay
from go_study.search import choose


@pytest.mark.parametrize("size", [7, 9])
@pytest.mark.parametrize("kind", ["puct", "gumbel"])
def test_search_honors_pre_root_history_below_a_pass(size, kind):
    """Repeat the same search with and without a particular earlier coloring."""
    # When A1 predates D1, White never held just these four stones alone.
    sequences = ["A1 A2 pass B2 pass C2 pass D1 B1", "pass A2 pass B2 pass C2 pass D1 A1 pass B1"]
    roots = [replay(size, [action(size, c) for c in seq.split()]) for seq in sequences]
    assert roots[0].prompt == roots[1].prompt
    a = action(size, "C1")
    alt = action(size, "G7")
    for root, allowed in zip(roots, (True, False), strict=True):
        # C1 removes all three Black stones and only the longer history forbids that result.
        child = root.play(root.pass_move)
        assert not child.done and child.legal[a] == allowed
        assert ((0, root.white) in root.seen) != allowed
        if allowed:
            assert child.play(a).stones == (0, root.white)
        revisited = []

        def script(states, root=root, child=child, allowed=allowed, revisited=revisited):
            """Make the placement attractive even where repetition should mask it out."""
            logits = np.zeros((len(states), root.pass_move + 1))
            for i, state in enumerate(states):
                suffix = state.moves[len(root.moves):]
                if not suffix:
                    logits[i, root.pass_move] = 100
                elif suffix == (root.pass_move,):
                    assert state.prompt == child.prompt and state.legal[a] == allowed
                    logits[i, a], logits[i, alt] = 100, 50
                elif len(suffix) == 2 and suffix[0] == root.pass_move:
                    revisited.append(suffix[1])
            return logits, np.zeros(len(states))

        choose([root], script, [23], kind, train=False, trials=16)
        assert revisited and revisited[0] == (a if allowed else alt)
        if not allowed:
            assert a not in revisited

def test_history_counter_counts_legal_changes_and_rejects_erased_masks():
    """Only forbidden reproductions of *earlier* boards count in this comparison."""
    from dataclasses import replace

    from go_study.history_audit import inspect

    s = replay(7, [action(7, c) for c in ["pass", "A2", "pass", "B2", "pass", "C2",
                                      "pass", "D1", "A1", "pass", "B1", "pass"]])
    d = {"legal":list(s.placements)}
    assert inspect(s, d) == [action(7, "C1")]
    no_past = replace(s, seen=frozenset({s.stones}))
    assert inspect(no_past, {"legal":list(no_past.placements)}) == []
    with pytest.raises(ValueError, match="mask"):
        inspect(s, {"legal":list(no_past.placements)})
    # A single-stone suicide that would leave the *current* board unchanged
    # remains forbidden in both cases. Passing is still permitted.
    s = replay(7, [49, 7, 49, 1])
    assert not s.legal[0] and s.legal[-1]
    assert inspect(s, {"legal":list(s.placements)}) == []
