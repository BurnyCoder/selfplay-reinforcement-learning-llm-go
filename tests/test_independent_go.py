"""CPU audit of both referees and signed pass returns. No model or engine launch.

Run as a script to include the archived games under results/local. A normal test
run uses only synthetic positions and never requires the optional archives.
"""
import argparse
import json
from collections import Counter

import numpy as np
import pytest
from sgfmill.boards import Board

from go_study.go import State, replay
from go_study.records import read_lines, write_json
from go_study.registry import LOCAL, RESULTS, digest
from go_study.search import choose


@pytest.mark.parametrize("kind", ["alphazero", "puct", "gumbel"])
@pytest.mark.parametrize("size", [7, 9])
def test_counterfactual_pass_returns(kind, size):
    """Make passing certain, then invert which player wins under area scoring."""
    p = size**2
    states = [replay(size, moves) for moves in ([p], [0, p], [0, 1, p], [0, 1, 2, p])]

    def pass_only(batch):
        # A terminal position has no policy. There should only be a root call.
        assert batch == states
        scores = np.zeros((len(batch), p + 1))
        scores[:, p] = 100
        return scores, np.zeros(len(batch))

    decisions = choose(states, pass_only, range(len(states)), kind, trials=1)
    # White wins by komi on the empty and evenly occupied boards. Black wins
    # with a lone stone, but loses when ahead by just one stone with neutral space.
    for d, z in zip(decisions, (1, 1, 1, -1), strict=True):
        assert d.move == p and d.visits[p] == 1 and d.evaluations == 1
        assert d.q[p] == z


def successors(board, seen, color):
    """Enumerate all alternatives by direct play, independently of bitboards.

    sgfmill removes stones but leaves positional superko to its caller.
    https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html
    https://tromp.github.io/go.html (rules 6–9)
    """
    legal = {}
    for row, col in board.board_points:
        if board.get(row, col) is None:
            child = board.copy()
            child.play(row, col, color)
            if frozenset(child.list_occupied_points()) not in seen:
                legal[row * board.side + col] = child
    legal[board.side**2] = board
    return legal


def greedy_choice(game, ply):
    """Match the evaluation and language rules in search.py and az_search.py."""
    return "mode" in game or (game["search"] == "alphazero" and ply >= 30)


def count_known_loss(game, counts):
    """Classify a completed second pass using the checked terminal root record."""
    move = game["size"]**2
    d = game["decisions"][-1]
    if "q" not in d or not d["visits"][move] or len(d["legal"]) == 1 or d["q"][move] != -1:
        return
    counts["played_known_loss"] += 1
    greedy = greedy_choice(game, len(game["moves"]) - 1)
    counts["greedy_known_loss" if greedy else "sampled_known_loss"] += 1
    # A sampled move can also have the highest count. Tied maxima are included.
    counts["max_visits_known_loss"] += int(d["visits"][move] == max(d["visits"]))


def check_game(game, counts):
    """Rebuild the referee inputs and check the recorded targets at each searched root."""
    size, moves = game["size"], game["moves"]
    p = size**2
    komi = {7: 9, 9: 7}[size]  # protocol/study.toml, indexed by board size
    board, seen, state = Board(size), {frozenset()}, State(size)
    opening = game.get("opening", [])
    assert moves[:len(opening)] == opening
    records = [None] * len(opening) + game["decisions"]
    for ply, (move, d) in enumerate(zip(moves, records, strict=True)):
        assert not state.done
        options = successors(board, seen, "bw"[ply % 2])
        assert set(state.placements) == set(options)
        if ply >= len(opening) and ("mode" not in game or game["opponent"] == "start"
                                    or (-1)**ply == game["color"]):
            assert d["legal"] == sorted(options)
            visits, q = d["visits"], d["q"]
            budget = 0 if game.get("mode") == "direct" else 16
            assert len(visits) == len(q) == p + 1 and sum(visits) == budget
            assert all(type(v) is int and v >= 0 and (not v or a in options)
                       for a, v in enumerate(visits))
            assert all(-1 <= v <= 1 and (visits[a] or v == 0) for a, v in enumerate(q))
            if budget:
                assert d["target"] == [v / budget for v in visits] and visits[move]
                counts["searched"] += 1
                if greedy_choice(game, ply):
                    assert visits[move] == max(visits)
                if ply and moves[ply-1] == p and visits[p]:
                    # Check even passes visited in search but never played.
                    z = int(np.sign(board.area_score() - komi)) * (-1)**ply
                    assert q[p] == z
                    counts["visited_second_pass"] += 1
            else:
                assert d["policy"][move] == max(d["policy"])
                counts["direct"] += 1
        board = options[move]
        stones = frozenset(board.list_occupied_points())
        seen.add(stones)
        state = state.play(move)
        assert state.stones == tuple(sum(1 << (r*size+c) for s, (r, c) in stones if s == color)
                                     for color in "bw")
        counts["plies"] += 1
    assert moves[-2:] == [p, p] and state.done
    assert board.area_score() - komi == state.margin == game["margin"]
    assert int(np.sign(state.margin)) == state.winner == game["winner"]
    if "points" in game:
        assert game["points"] == (1 + game["color"] * state.winner) / 2
    count_known_loss(game, counts)
    counts["games"] += 1


def test_replay_rejects_an_extra_turn():
    """A signed margin alone must never validate an interrupted or overlong game."""
    record = {"size": 9, "decisions": [], "margin": -7, "winner": -1}
    for moves in ([81], [81, 81, 81]):
        with pytest.raises(AssertionError):
            check_game(dict(record, moves=moves, opening=moves), Counter())


def test_sampled_pass_can_also_be_a_maximum():
    """Distinguish a sampling rule from the rank of the move it happens to select."""
    counts = Counter()
    state = replay(9, [0, 1, 2, 81])
    assert state.play(81).winner == -1
    visits = [0]*82
    visits[3] = visits[81] = 8
    decision = {"q": [0]*81 + [-1], "visits": visits, "legal": list(state.placements)}
    game = {"size": 9, "search": "alphazero", "moves": [*state.moves, 81], "decisions": [decision]}
    count_known_loss(game, counts)
    count_known_loss(dict(game, mode="alphazero"), counts)
    assert counts["sampled_known_loss"] == counts["greedy_known_loss"] == 1
    assert counts["max_visits_known_loss"] == counts["played_known_loss"] == 2


def archive_sources():
    """Require each identified source so missing files never appear as passing checks."""
    pilot = "dev-pilot-post-A-02"
    base = "dev-control-base-A-03"
    blocks = {pilot: 16, base: 1, "dev-timing9-post-A-01": 3, "dev-language-post-L-plain-02": 1}
    sources = {run: [LOCAL/run/"blocks"/f"{i:02}.jsonl.zst" for i in range(1, n+1)]
               for run, n in blocks.items()}
    for run, name in [(pilot, "head-to-head"), (pilot, "matches"), (base, "dev-match-base")]:
        sources[name] = [LOCAL/run/(name + ".jsonl.zst")]
    return sources


def source_hashes(sources):
    """Make the replay inputs identifiable without embedding machine-specific paths."""
    return {path.relative_to(LOCAL).as_posix(): digest(path)
            for files in sources.values() for path in files}


def archive_counts(sources):
    """Yield the checked counts once per archive after every file passes."""
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    for name, files in sources.items():
        counts = Counter()
        for path in files:
            before = counts["games"]
            for game in read_lines(path):
                check_game(game, counts)
            assert counts["games"] > before, path
        yield {"archive": name, **counts}


def aggregate(rows, hashes):
    """Give every row the same columns, including zero counts for inapplicable cases."""
    fields = ("games", "plies", "searched", "direct", "visited_second_pass", "played_known_loss",
              "sampled_known_loss", "greedy_known_loss", "max_visits_known_loss")
    archives = [{"archive": row["archive"], **{k: row.get(k, 0) for k in fields}} for row in rows]
    totals = {k: sum(row[k] for row in archives) for k in fields}
    return {"archives": archives, "totals": totals, "sha256": hashes}


def main():
    """Publish only a complete replay of files unchanged over the course of the run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Save counts and source hashes in results/checks")
    args = parser.parse_args()
    sources = archive_sources()
    hashes = source_hashes(sources)
    rows = []
    for row in archive_counts(sources):
        print(json.dumps(row), flush=True)
        rows.append(row)
    if args.record:
        if source_hashes(sources) != hashes:
            raise RuntimeError("Game files changed during replay")
        write_json(RESULTS / "checks" / "independent-go.json", aggregate(rows, hashes))


if __name__ == "__main__":
    main()
