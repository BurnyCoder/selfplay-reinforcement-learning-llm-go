"""Rules-only paired openings. Split by full symmetries before sampling any matches."""
import random
from functools import cache

from .go import State, points, transform
from .registry import DESIGN, stable_seed


def history_key(size, moves):
    """One transformation must apply to the entire ordered move history."""
    return min(tuple(t[m] for m in moves) for t in (transform(size, i) for i in range(8)))


def family(state):
    """Canonical colored stones and turn identify transpositions and board symmetries."""
    occupied = [list(points(bits)) for bits in state.stones]
    forms = []
    for sym in range(8):
        t = transform(state.size, sym)
        forms.append(tuple(sum(1 << t[p] for p in group) for group in occupied))
    return state.size, state.turn, *min(forms)


@cache
def bank(size, extra=()):
    """Generate the locked test set first, then reject overlapping development families."""
    ev = DESIGN["evaluation"]
    positions, prefixes = set(), set()
    banks = []
    # Generate extra families last, without perturbing either of the original banks.
    for seed in (ev["test_seed"], ev["development_seed"], *extra):
        rng = random.Random(stable_seed("openings", size, seed))
        histories = []
        for length in ev["lengths"]:
            filled = 0
            while filled < ev["per_length"]:
                s = State(size)
                for _ in range(length):
                    choices = [m for m in s.placements if m != s.pass_move]
                    if not choices:
                        break
                    s = s.play(rng.choice(choices))
                if len(s.moves) < length:
                    continue
                pos, prefix = family(s), history_key(size, s.moves)
                if pos in positions or prefix in prefixes:
                    continue
                histories.append(s.moves)
                positions.add(pos)
                prefixes.add(prefix)
                filled += 1
        banks.append(tuple(histories))
    return tuple(banks)
