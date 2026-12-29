"""Reproduce the numerical pilots' statistical review from the archived games on CPU.

Run from the repository root with uv run --no-sync python -m go_study.independent_statistics.
The experiment's code is deliberately absent from the imports. No networks are loaded.
"""
import csv
import hashlib
import io
import json
import math
import random
import sys
import tomllib
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np
import zstandard
from sgfmill.boards import Board

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DESIGN = tomllib.loads((ROOT / "protocol/study.toml").read_text(encoding="utf-8"))
DEPTHS = DESIGN["evaluation"]["lengths"]
MODES = ("puct", "direct")


def read(name):
    """Use the archived summaries as comparison targets."""
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def registration():
    """Check the frozen random sample and invert the exact upper tail under a seed-level null."""
    seeds = DESIGN["seeds"]
    n = len(seeds)
    assert seeds == random.Random(20261226).sample(range(10000000, 89999999), n)
    assert set(seeds).isdisjoint(DESIGN["development"])
    with (ROOT / "protocol/jobs.csv").open(encoding="utf-8") as file:
        jobs = list(csv.DictReader(file))
    data = read("study")
    assert len({j["run_id"] for j in jobs}) == len(jobs) == data["counts"]["jobs"]
    total = sum(int(j["endpoint_games"]) + int(j["interim_games"]) for j in jobs)
    assert total == data["counts"]["evaluation_games"]
    assert data["counts"]["evaluated"] == 0
    for arm, decision in data["assessment"]["decisions"].items():
        assert [int(j["seed"]) for j in jobs if j["start"]+"-"+j["arm"] == arm] == seeds
        assert decision["observed"] == 0 and decision["bounds"] == [0, n]
        assert decision["p"] is None and decision["interval"] is None

    def tail(k, p):
        return math.fsum(math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(k, n+1))

    cutoff = next(k for k in range(n+1) if tail(k, 0.5) <= DESIGN["evaluation"]["alpha"])
    games = 2 * 2 * len(DEPTHS) * DESIGN["evaluation"]["per_length"]
    threshold = math.ceil(2 * games * DESIGN["evaluation"]["threshold_pp"] / 100) / 2
    print(f"Registered jobs {len(jobs)}, evaluated {data['counts']['evaluated']}. "
          f"Minimum gain {threshold:g} points over {games} games per seed.")
    print(f"Design cutoff {cutoff}/{n}, tail {tail(cutoff, .5):.9f}, power at 0.8 {tail(cutoff, .8):.9f}.")


def archive(run, name, sha):
    """Require the same raw archives that the public summaries identify."""
    path = RESULTS / "local" / run / f"{name}.jsonl.zst"
    with path.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == sha, path
    with zstandard.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def positions(size, moves):
    """Replay stones, tracking positional superko separately as required by sgfmill.

    https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html
    """
    board = Board(size)
    stones = frozenset()
    seen = {stones}
    passes = 0
    for ply, move in enumerate(moves):
        assert passes < 2 and 0 <= move <= size**2
        if move == size**2:
            passes += 1
        else:
            passes = 0
            board.play(*divmod(move, size), "bw"[ply % 2])
            stones = frozenset(board.list_occupied_points())
            assert stones not in seen
            seen.add(stones)
        yield board, stones


def family(size, stones):
    """Compare colored stones under all four rotations with and without reflection."""
    board = np.zeros((size, size), dtype=np.int8)
    for color, point in stones:
        board[point] = 1 if color == "b" else -1
    return min(np.rot90(a, k).tobytes() for a in (board, board.T) for k in range(4))


def replay(run, name, sha):
    """Score each complete match from Black's area margin, then orient to the named player."""
    scores, openings, seeds = {}, {}, {}
    for g in archive(run, name, sha):
        size, moves, side = g["size"], g["moves"], g["color"]
        opening, index = tuple(g["opening"]), g["opening_id"]
        assert moves[:len(opening)] == list(opening) and moves[-2:] == [size**2]*2
        assert len(opening) in DEPTHS and openings.setdefault(index, opening) == opening
        board, _ = list(positions(size, moves))[-1]
        komi = DESIGN["calibration"]["komi"][DESIGN["calibration"]["boards"].index(size)]
        margin = board.area_score() - komi
        winner = (margin > 0) - (margin < 0)
        assert (margin, winner) == (g["margin"], g["winner"])
        points = (1 + side*winner) / 2
        key = (g["mode"], g["checkpoint"], g["opponent"], index, side)
        assert key not in scores and points == g["points"]
        assert seeds.setdefault(key[2:], g["match_seed"]) == g["match_seed"]
        scores[key] = points
    assert len(set(seeds.values())) == len(seeds)
    assert set(openings) == set(range(len(openings)))
    assert Counter(map(len, openings.values())) == {d: len(openings)//len(DEPTHS) for d in DEPTHS}
    return scores, openings


def check_overlap(report, banks):
    """Compare every same-turn self-play position to the paired opening endpoints."""
    size = report["config"]["size"]
    run = report["training"]["run_id"]
    targets = {family(size, list(positions(size, h))[-1][1]) for h in banks}
    assert len(targets) == len(banks)
    games = 0
    for block in report["training"]["blocks"]:
        for g in archive(run, f"blocks/{block['block']:02d}", block["raw_sha256"]):
            assert g["source"] == "pure" and g["size"] == size
            games += 1
            for depth, (_, stones) in enumerate(positions(size, g["moves"]), 1):
                if depth % 2 == 0 and len(stones) <= max(DEPTHS):
                    assert family(size, stones) not in targets, g["id"]
    assert games == sum(b["games"] for b in report["training"]["blocks"])
    print(f"{run} training games {games}, distinct opening families {len(targets)}, overlaps 0.")
    return targets


def sensitivity(pairs, openings):
    """Enumerate resampling outcomes per depth. Convolve probability mass across depths."""
    groups = defaultdict(list)
    for i, points in enumerate(pairs):
        groups[len(openings[i])].append(points)
    mass, offset = np.ones(1), 0
    for group in groups.values():
        sums = np.array([sum(sample) for sample in product(group, repeat=len(group))])
        offset += sums.min()
        mass = np.convolve(mass, np.bincount(sums - sums.min()) / len(sums))
    endpoints = offset + np.searchsorted(mass.cumsum(), [.025, .975])
    return endpoints * 100 / (4 * len(pairs))


def head_to_head(report, path):
    """Keep both colors and modes together, including draws in the denominator."""
    data = read(path)
    run = report["training"]["run_id"]
    assert data["source"] == run and not data["overlap"]["families"]
    assert data["weights"] == {k: report["reload"]["exports"][k] for k in ("start", "final")}
    scores, openings = replay(run, Path(path).name, data["sha256"])
    assert len(scores) == 4*len(openings) == len(data["games"])
    pairs = {}
    for mode in MODES:
        rows = [[scores[mode, "final", "start", i, side] for side in (1, -1)] for i in sorted(openings)]
        flat = [x for row in rows for x in row]
        ref = data["scores"][mode]
        assert [sum(col) for col in zip(*rows)] == [ref["black"], ref["white"]]
        wdl = [flat.count(x) for x in (1, .5, 0)]
        assert wdl == [ref["wins"], ref["draws"], ref["losses"]]
        assert sum(flat) == ref["points"] and 100*sum(flat)/len(flat) == ref["score"]
        pairs[mode] = np.array([int(2*sum(row)) for row in rows])
        print(f"{run} {mode} W/D/L {wdl}, point rate {ref['score']}%, "
              f"range {sensitivity(pairs[mode], openings).tolist()}%")
    diff = pairs["puct"] - pairs["direct"]
    print(f"Search minus direct {25*diff.mean()} pp, range {sensitivity(diff, openings).tolist()} pp")
    return set(openings.values())


def fixed(report):
    """Check the complete six-opponent schedule and the three nested panel means."""
    ev = report["evaluation"]
    scores, openings = replay(ev["run_id"], "matches", ev["matches_sha256"])
    bots = DESIGN["evaluation"]["settings"]
    assert not ev["overlap"]["families"] and ev["scores"] == ev["sensitivity"]
    assert len(scores) == ev["scheduled"] == ev["executed"] == 8*len(bots)*len(openings)
    for mode, stage in product(MODES, ("start", "final")):
        info = ev["scores"][mode][stage]
        rates = []
        for bot in bots:
            pts = [scores[mode, stage, bot, i, c] for i in openings for c in (1, -1)]
            r = info["opponents"][bot]
            assert [pts.count(p) for p in (1, .5, 0)] == [r["wins"], r["draws"], r["losses"]]
            rates.append(100*sum(pts)/len(pts))
        assert info["panels"] == {"primary": sum(rates[:2])/2, "four": sum(rates[:4])/4,
                                  "five": (sum(rates[:4])+sum(rates[4:])/2)/5}
        print(f"{mode} {stage} rates (%) {rates}, primary {info['panels']['primary']}%")
    print(f"Fixed games {len(scores)}, opponent order {bots}.")
    return set(openings.values())


def main():
    """Fail on inconsistent records rather than silently dropping an incomplete pair."""
    if not __debug__:
        raise RuntimeError("The audit requires Python assertions")
    registration()
    pilot = read("runs/dev-pilot-post-A-02")
    base = read("runs/dev-control-base-A-03")
    paired = head_to_head(pilot, "checks/head-to-head")
    panel = fixed(pilot)
    assert not paired.intersection(panel)
    post_families = check_overlap(pilot, paired | panel)
    base_families = check_overlap(base, head_to_head(base, "challenges/dev-match-base"))
    assert post_families.isdisjoint(base_families)
    print("All matches checked", pilot["evaluation"]["executed"] + 4*(len(paired)+len(base_families)))


if __name__ == "__main__":
    # Keep numerical output reproducible without modifying the report on ordinary verification.
    output = io.StringIO()
    with redirect_stdout(output):
        main()
    print(output.getvalue(), end="")
    review = ROOT / "reports/reviews/independent-statistics.md"
    before, previous, after = review.read_text(encoding="utf-8").split("<!-- computed -->")
    current = "\n\n```text\n" + output.getvalue() + "```\n\n"
    if sys.argv[1:] == ["--write"]:
        review.write_text(f"{before}<!-- computed -->{current}<!-- computed -->{after}", encoding="utf-8")
    elif previous != current:
        raise ValueError("Replayed numbers differ from the statistical review")
