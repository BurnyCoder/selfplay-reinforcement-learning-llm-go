"""Recount archived development games without the project scorer, model or match runner."""
import csv
from collections import Counter
from itertools import product
from math import comb

from sgfmill.boards import Board

from .records import read_json, read_lines
from .registry import DESIGN, LOCAL, PROTOCOL, RESULTS, ROOT, digest

POST = "dev-pilot-post-A-02"
BASE = "dev-control-base-A-03"
MODES = ("puct", "direct")
LENGTHS = DESIGN["evaluation"]["lengths"]
BOTS = DESIGN["evaluation"]["settings"]
REPORT = ROOT / "reports/reviews/archived-matches.md"


def check(ok, context):
    """Keep consistency checks active even under python -O."""
    if not ok:
        raise ValueError(f"Inconsistent archived evidence: {context}")


def verified_rows(run, name, sha):
    """Only read full, unchanged archives identified by the public records."""
    path = LOCAL / run / (name + ".jsonl.zst")
    check(digest(path) == sha, path)
    return read_lines(path)


def input_text(board, ply, last):
    """Rebuild the numerical player's input from sgfmill stones, per go.State.prompt."""
    size = board.side
    passed = last == size**2
    name = "P0" if passed else "ABCDEFGHJ"[last % size] + str(1 + last // size)
    header = f"Go {size}x{size} komi 7 turn {'BW'[ply % 2]} last {name} passes {int(passed)}"
    symbols = {None: ".", "b": "X", "w": "O"}
    rows = [" ".join(symbols[board.get(y, x)] for x in range(size)) for y in reversed(range(size))]
    return "\n".join([header, *rows, "Move", ""])


def training_inputs(run, source):
    """Positive control for the input comparison using known matches from the first training game."""
    updates = verified_rows(run, "updates", source["audit"]["replay"]["sha256"])
    game = next(verified_rows(run, "blocks/01", source["training"]["blocks"][0]["raw_sha256"]))
    trained, expected = Counter(), {}
    for update in updates:
        for key, text in zip(update["examples"], update["prompts"], strict=True):
            trained[text] += 1
            prefix, _, index = key.rpartition("/")
            if prefix == game["id"] and int(index):
                expected[int(index)] = text
    check(trained.total() == source["training"]["examples"], "retained training positions")
    check(expected, "no reference positions")
    board = Board(game["size"])
    for ply, move in enumerate(game["moves"]):
        if ply in expected:
            check(input_text(board, ply, game["moves"][ply-1]) == expected.pop(ply), "prompt control")
        if move != board.side**2:
            board.play(*divmod(move, board.side), "bw"[ply % 2])
    check(not expected, "missing reference positions")
    return trained


def replay(game, trained, counts):
    """Use https://tromp.github.io/go.html plus the pilot's size and compensation."""
    size, moves, opening = game["size"], game["moves"], game["opening"]
    check(size == 9 and moves[:len(opening)] == opening and len(opening) in LENGTHS, opening)
    board, seen, passes = Board(size), {frozenset()}, 0
    check(len(game["decisions"]) == len(moves) - len(opening), "decision count")
    for ply, move in enumerate(moves):
        check(passes < 2 and 0 <= move <= size**2, (ply, move))
        if ply >= len(opening):
            decision = game["decisions"][ply - len(opening)]
            actor = game["color"] == (-1)**ply
            check(decision["role"] == ("player" if actor else game["opponent"]), "player")
            if actor or game["opponent"] == "start":
                criterion = decision["visits" if game["mode"] == "puct" else "policy"]
                check(criterion[move] == max(criterion), "move selection")
                check(sum(decision["visits"]) == game["trials"], "root visits")
            if actor and game["checkpoint"] == "final":
                counts["turns"] += 1
                counts["seen"] += input_text(board, ply, moves[ply-1]) in trained
        # sgfmill checks occupancy and captures, but leaves positional superko to its caller.
        # https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html
        if move == size**2:
            passes += 1
        else:
            passes = 0
            board.play(*divmod(move, size), "bw"[ply % 2])
            stones = frozenset(board.list_occupied_points())
            check(stones not in seen, "positional superko")
            seen.add(stones)
    margin = board.area_score() - 7
    winner = (margin > 0) - (margin < 0)
    points = (1 + winner * game["color"]) / 2
    check(passes == 2 and (margin, winner, points) == (game["margin"], game["winner"], game["points"]),
          "termination or score")
    return points


def recount(run, name, record, trained):
    """Require the full Cartesian product, matching the same history and colors in both modes."""
    fixed = name == "matches"
    stages, bots, per_length = (("start", "final"), BOTS, 1) if fixed else (("final",), ["start"], 4)
    expected = set(product(MODES, stages, bots, range(len(LENGTHS)*per_length), (1, -1)))
    histories, seeds, counts, points = {}, {}, Counter(), {}
    for game in verified_rows(run, name, record["matches_sha256" if fixed else "sha256"]):
        key = tuple(game[k] for k in ("mode", "checkpoint", "opponent", "opening_id", "color"))
        mode, _, bot, index, color = key
        check(key in expected and game["run_id"] == (run if fixed else record["id"]), key)
        expected.remove(key)
        check(game["trials"] == (DESIGN["search"]["simulations"] if mode == "puct" else 0), key)
        opening = tuple(game["opening"])
        check(histories.setdefault(index, opening) == opening, key)
        check(seeds.setdefault((bot, index, color), game["match_seed"]) == game["match_seed"], key)
        points[key] = replay(game, trained, counts)
    check(not expected and len(set(histories.values())) == len(histories), "incomplete opening pairs")
    check(Counter(map(len, histories.values())) == dict.fromkeys(LENGTHS, per_length), "opening lengths")
    return points, histories, counts


def summarize(points, expected):
    """Validate all win/draw/loss totals, with separate points for each color."""
    tally = Counter(x for _, x in points)
    colors = [sum(x for c, x in points if c == color) for color in (1, -1)]
    n = len(points)
    if "n" in expected:  # Fixed opponents store color percentages, checkpoint pairs store points.
        colors = [200*x/n for x in colors]
    check([expected[k] for k in ("black", "white")] == colors, "color split")
    record = [tally[x] for x in (1, .5, 0)]
    check([expected[k] for k in ("wins", "draws", "losses")] == record, "outcome counts")
    check(expected.get("n", expected.get("games")) == n and expected["points"] == tally[1]+.5*tally[.5],
          "match points")
    check(expected["score"] == 100*expected["points"]/n, "percentage")
    return "/".join(map(str, record))


def fixed_scores(points, record):
    """KataGo's two visit caps contribute a single opponent to the largest panel."""
    rows = []
    for mode, stage in product(MODES, ("start", "final")):
        results, percentages = [], []
        scores = record["scores"][mode][stage]
        for bot in BOTS:
            games = [(key[-1], x) for key, x in points.items() if key[:3] == (mode, stage, bot)]
            results.append(summarize(games, scores["opponents"][bot]))
            percentages.append(100*sum(x for _, x in games)/len(games))
        primary = sum(percentages[:2])/2
        four = sum(percentages[:4])/4
        five = (4*four + sum(percentages[4:])/2)/5
        check(scores["panels"] == {"primary": primary, "four": four, "five": five}, "panel score")
        rows.append(f"| {mode} | {stage} | {results[BOTS.index('uniform')]} | {primary:g}% | "
                    f"{four:g}% | {five:g}% |")
    return rows


def comparison(points, histories, record, label):
    """Post hoc check. Drop one entire opening length at a time, keeping color pairs intact."""
    rows = []
    for mode in MODES:
        games = [(len(histories[key[-2]]), key[-1], x) for key, x in points.items() if key[0] == mode]
        score = summarize([(c, x) for _, c, x in games], record["scores"][mode])
        wins = [sum(x == 1 for k, _, x in games if k != d) for d in LENGTHS]
        kept = len(games) - sum(k == LENGTHS[0] for k, _, _ in games)
        rows.append(f"| {label} | {mode} | {score} | {', '.join(map(str, wins))} | {kept} |")
    return rows


def registration(study):
    """Sum the exact upper tail under the null and a design alternative, independently of SciPy."""
    with (PROTOCOL / "jobs.csv").open(encoding="utf-8", newline="") as stream:
        jobs = [r for r in csv.DictReader(stream) if r["start"]+"-"+r["arm"] == DESIGN["primary"]]
    n = len(jobs)
    check([int(job["seed"]) for job in jobs] == DESIGN["seeds"], "training seeds")
    check(not any((RESULTS / "runs" / (job["run_id"]+".json")).exists() for job in jobs),
          "this review predates the first registered Base A release")
    decision = study["assessment"]["decisions"][DESIGN["primary"]]
    pending = {"observed": 0, "successes": 0, "bounds": [0, n], "interval": None, "p": None,
               "verdict": "pending"}
    check(decision == pending, "registered decision")

    def tail(k, p):
        return sum(comb(n, i)*p**i*(1-p)**(n-i) for i in range(k, n+1))

    cutoff = next(k for k in range(n+1) if tail(k, .5) <= DESIGN["evaluation"]["alpha"])
    return (f"No registered Base A result is available. The cutoff is {cutoff} of {n} independent "
            f"training seeds. At that cutoff the null upper tail is {tail(cutoff,.5):.8f} and the power "
            f"at a success probability of 0.8 is {tail(cutoff,.8):.8f}. These are design calculations. "
            "There is no observed p-value or confidence interval.")


def report():
    """Build the review only after checking raw games and the released numerators and denominators."""
    study = read_json(RESULTS / "study.json")
    fixed, pairs, exposure, openings = [], [], [], set()
    for run, label, name, path in (
        (POST, "Post", "head-to-head", "checks/head-to-head.json"),
        (BASE, "Base", "dev-match-base", "challenges/dev-match-base.json"),
    ):
        source = read_json(RESULTS / "runs" / (run + ".json"))
        trained = training_inputs(run, source)
        for archive in (("matches", name) if run == POST else (name,)):
            panel = archive == "matches"
            record = source["evaluation"] if panel else read_json(RESULTS / path)
            points, histories, counts = recount(run, archive, record, trained)
            check(openings.isdisjoint(histories.values()), "reused opening")
            openings.update(histories.values())
            if panel:
                check(record["scheduled"] == record["executed"] == len(points), "pilot schedule")
                fixed = fixed_scores(points, record)
            else:
                check(record["source"] == run, "checkpoint source")
                pairs.extend(comparison(points, histories, record, label))
            exposure.append(f"| {label} | {archive} | {len(points)} | {trained.total():,} | "
                            f"{counts['turns']:,} | {counts['seen']:,} |")
    return f"""# Independent recount of the archived development matches

{registration(study)} [Registered test](../preregistration.md#decision-and-uncertainty) · [Assignments](../../protocol/jobs.csv) · [Decision record](../../results/study.json) · [Exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)

## Trained checkpoint against its own start

Both players use [PUCT search](../standardized-methods-review.md#what-the-two-searches-teach-qwen) or both play directly. The first score column counts wins, draws and losses for the trained player. The last two columns show a retrospective check. Omit each opening length in turn ({", ".join(map(str, LENGTHS))} moves respectively) and keep both colors for every remaining opening.

| Player | Mode | W/D/L | Wins after each omission | Games per omission |
|---|---|---:|---|---:|
{chr(10).join(pairs)}

Neither trained player won a searched majority, even after any one omission. The [Post comparison](../../results/checks/head-to-head.json) was exploratory. The [Base comparison](../../results/challenges/dev-match-base.json) did not qualify for the [reserved repeat](../runs.md#head-to-head-priority). The starting checkpoints, training volumes and openings differ. Reusing these games measures sensitivity to the openings. It cannot measure variation across training seeds.

## Post pilot against fixed opponents

The [fixed panel](../../results/runs/{POST}.json) scores a win as one point and a draw as half. The primary panel averages the tactical and classical search bots. The next adds uniform and eye-avoiding play. The largest averages both KataGo settings before counting that engine once. The two wins against uniform play were in different modes and at different checkpoints.

| Mode | Export | Uniform W/D/L | Primary | Four opponents | Five opponents |
|---|---|---:|---:|---:|---:|
{chr(10).join(fixed)}

## Exposure and verification limits

For each trained player's turn, reconstruct the [root prompt](../../src/go_study/go.py) and compare the entire string to every input in that run’s retained optimizer batches. Count turns with a match, including repeated turns. As a positive control, the same reconstruction recovered every selected prompt after the first move in the first training game of each run. Both Post rows use the same training examples.

This retrospective check excludes search leaves, related positions, discarded batches and language pretraining. It cannot establish that all sources of data leakage are absent.

| Player | Archive | Games | Training examples | Trained turns | Matching turns |
|---|---|---:|---:|---:|---:|
{chr(10).join(exposure)}

The [recount](../../src/go_study/check_archived_matches.py) checks file hashes, unique pairings, colors and recorded match seeds. It replays every move with [sgfmill](https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html), rejects repeated boards on placements, requires two closing passes and subtracts the [registered komi](../../protocol/study.toml) from Black’s [area margin](https://tromp.github.io/go.html). It checks the chosen moves against saved probabilities or visits. It cannot establish that the models emitted those vectors. [KataGo seeds](../../src/go_study/katago.py) label queries and do not control the engine’s internal randomness.

Use the [CPU setup](../../docs/audit.md#independent-scientific-review). Place the compressed match and update files and `blocks/01.jsonl.zst` under `results/local/RUN_ID/` from the [Post](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/{POST}) and [Base](https://huggingface.co/datasets/BurnyCoder/qwen-go-selfplay/tree/main/runs/{BASE}) archives. Run `uv run --no-sync python -m go_study.check_archived_matches` to print this review from the records. No player or engine runs.
"""


if __name__ == "__main__":
    print(report(), end="")
