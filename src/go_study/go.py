"""Exact small-board referee following https://tromp.github.io/go.html rules 1–9.

Bit zero is A1, rows grow northwards and the last action passes. Two Python
integers hold the stones. History compares entire boards, never hash values alone.
"""
from dataclasses import dataclass, field
from functools import cache, cached_property
from operator import index

import numpy as np

from .registry import DESIGN

COLS = "ABCDEFGHJ"
KOMI = dict(zip(DESIGN["calibration"]["boards"], DESIGN["calibration"]["komi"], strict=True))


def coordinate(n, move):
    """Render a zero-based move using the Go Text Protocol, which skips I."""
    if move == n*n:
        return "pass"
    if not 0 <= move < n*n:
        raise ValueError(f"Outside {n}x{n}: {move}")
    return COLS[move % n] + str(1 + move // n)


def action(n, text):
    """Decode a point or pass. Reject resignations and malformed engine responses."""
    if text.lower() == "pass":
        return n*n
    if len(text) != 2 or text[0].upper() not in COLS[:n] or text[1] not in "123456789"[:n]:
        raise ValueError(f"Invalid coordinate {text!r}")
    return (int(text[1])-1)*n + COLS.index(text[0].upper())


def points(bits):
    """Enumerate set bits once, from the least significant point upwards."""
    while bits:
        bit = bits & -bits
        yield bit.bit_length()-1
        bits ^= bit


@cache
def geometry(n):
    """Precompute horizontal edge masks so east and west steps never wrap."""
    full = (1 << (n*n))-1
    left = sum(1 << (n*y) for y in range(n))
    right = left << (n-1)

    def neighbors(bits):
        return ((bits & ~left) >> 1) | ((bits & ~right) << 1) | (bits >> n) | ((bits << n) & full)

    return full, neighbors, tuple(neighbors(1 << a) for a in range(n*n))


def regions(bits, neighbors):
    """Flood connected components by expanding all boundary points in parallel."""
    while bits:
        group = bits & -bits
        while True:
            boundary = neighbors(group)
            expanded = group | (boundary & bits)
            if expanded == group:
                break
            group = expanded
        yield group, boundary & ~group
        bits ^= group


def endangered(bits, free, neighbors):
    """Index all groups with exactly one liberty by that point, including shared liberties."""
    last = {}
    for group, border in regions(bits, neighbors):
        liberties = border & free
        if liberties.bit_count() == 1:
            last[liberties] = last.get(liberties, 0) | group
    return last


@dataclass(frozen=True)
class State:
    """Immutable branch state. Only play() and replay() advance games."""

    size: int
    black: int = 0
    white: int = 0
    moves: tuple[int, ...] = ()
    seen: frozenset[tuple[int, int]] = frozenset({(0, 0)})
    # A reversible eight-position text input for the primary player. Superko still uses all boards.
    recent: tuple[tuple[int, int], ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self):
        if self.size not in KOMI:
            raise ValueError("This protocol allows only sizes 7 and 9")

    @property
    def stones(self):
        return self.black, self.white

    @property
    def turn(self):
        """Black = +1 and White = −1, including immediately after a pass."""
        return 1 if len(self.moves) % 2 == 0 else -1

    @property
    def pass_move(self):
        return self.size**2

    @property
    def done(self):
        return self.moves[-2:] == (self.pass_move, self.pass_move)

    @cached_property
    def placements(self):
        """Compute every legal successor's stones once, handling capture before self-capture."""
        if self.done:
            return {}
        full, neighbors, adjacent = geometry(self.size)
        own, opp = self.stones if self.turn == 1 else self.stones[::-1]
        free = full ^ (own | opp)
        captures = endangered(opp, free, neighbors)
        selves = endangered(own, free, neighbors)
        result = {}
        for a in points(free):
            bit = 1 << a
            dead = captures.get(bit, 0)
            friends = own | bit
            # A group touching the new stone can save it if it has another liberty.
            if not dead and not adjacent[a] & free:
                losing = selves.get(bit, 0)
                if not adjacent[a] & (own ^ losing):
                    friends = own ^ losing
            pair = (friends, opp ^ dead) if self.turn == 1 else (opp ^ dead, friends)
            if pair not in self.seen:
                result[a] = pair
        result[self.pass_move] = self.stones
        return result

    @cached_property
    def legal(self):
        """Expose a read-only mask to actors. Terminal states have no actions."""
        mask = np.zeros(self.pass_move + 1, dtype=np.bool_)
        mask[list(self.placements)] = True
        mask.flags.writeable = False
        return mask

    def play(self, move):
        """Return a fresh state. Pass alone is exempt from the repeated-board ban."""
        a = index(move)
        if a not in self.placements:
            raise ValueError(f"Illegal action {a} at ply {len(self.moves)}")
        stones = self.placements[a]
        history = self.seen if a == self.pass_move else self.seen | {stones}
        return State(self.size, *stones, self.moves+(a,), history, (self.stones,)+self.recent[:6])

    @cached_property
    def margin(self):
        """Score the present board as-is. The study ends only after two passes."""
        full, neighbors, _ = geometry(self.size)
        score = self.black.bit_count() - self.white.bit_count() - KOMI[self.size]
        for group, border in regions(full ^ (self.black | self.white), neighbors):
            owners = int(bool(border & self.black)) - int(bool(border & self.white))
            score += group.bit_count() * owners
        return score

    @property
    def winner(self):
        """Signed outcome for Black. Never accept a truncation as a completed game."""
        if not self.done:
            raise ValueError("Incomplete game")
        return int(self.margin > 0) - int(self.margin < 0)

    @cached_property
    def rows(self):
        """Display north first so the top left point on 9×9 is A9."""
        n = self.size
        flat = "".join("X" if self.black >> i & 1 else "O" if self.white >> i & 1 else "."
                       for i in range(n*n))
        return tuple(flat[i:i+n] for i in range(n*n-n, -1, -n))

    @cached_property
    def prompt(self):
        """The actor receives no future moves, score, search recommendation or teacher features."""
        n = self.size
        last = coordinate(n, self.moves[-1]) if self.moves else "--"
        passed = int(last == "pass")
        # A two-character pass code keeps the header short and independent of the move history.
        last = "P0" if passed else last
        header = f"Go {n}x{n} komi {KOMI[n]} turn {'B' if self.turn==1 else 'W'} last {last} passes {passed}"
        return header + "\n" + "\n".join(" ".join(row) for row in self.rows) + "\nMove\n"


def replay(size, moves):
    """Validate a recorded prefix from the initial board, never from a board diagram."""
    state = State(size)
    for move in moves:
        state = state.play(move)
    return state


@cache
def transform(size, sym):
    """Map all actions by one of the eight square symmetries, preserving pass."""
    if not 0 <= sym < 8:
        raise ValueError("Invalid symmetry")
    result = []
    for move in range(size**2):
        y, x = divmod(move, size)
        if sym >= 4:
            x = size-1-x
        for _ in range(sym % 4):
            x, y = size-1-y, x
        result.append(y*size+x)
    return (*result, size**2)


def verify_replay(size, moves, require_terminal=True):
    """Independent check using https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html.

    sgfmill handles the stones. Enforce positional superko here and add komi ourselves.
    """
    from sgfmill.boards import Board

    board = Board(size)
    seen = {frozenset()}
    passes = 0
    for ply, move in enumerate(moves):
        if passes == 2 or not 0 <= move <= size**2:
            raise ValueError("Invalid move record")
        if move == size**2:
            passes += 1
            continue
        passes = 0
        row, col = divmod(int(move), size)
        if board.get(row, col) is not None:
            raise ValueError("Point occupied")
        board.play(row, col, "bw"[ply % 2])
        stones = frozenset(board.list_occupied_points())
        if stones in seen:
            raise ValueError("Repeated board")
        seen.add(stones)
    if require_terminal and passes != 2:
        raise ValueError("Incomplete game")
    return board.area_score() - KOMI[size]
