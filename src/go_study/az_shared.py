"""Share only the verified pre-update block of the probability experiment.

No annotated game or outcome from an evaluation becomes a training label. The
only permitted match-dependent choice is whether this experiment runs at all.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import az_report, az_terminal
from .records import read_json, read_lines, write_json
from .registry import LOCAL, RESULTS, digest
from .verbal import NAME, SOLVER, TERMINAL_RUN

FIRST = "blocks/01.jsonl.zst"
PROJECTED = RESULTS/"checks"/"terminal-projection.json"


def trigger():
    """Neither an interim score nor a single incomplete color group unlocks training."""
    data = read_json(az_report.RESULT)
    if (data["training"]["run_id"]!=NAME or data["model"]["language"]["revision"]!=SOLVER["revision"]
            or not az_terminal.needed(data["evaluation"]["panels"])):
        raise ValueError("The probability evaluation did not trigger terminal replay")
    return data


def donor(relative,source=None):
    """Match the pre-update file to the already frozen public manifest."""
    from .az_trace import TRAIN

    if relative not in (FIRST,TRAIN):
        raise ValueError("Only first-block searches and games can be shared")
    path = (source or LOCAL/NAME)/relative
    if digest(path)!=trigger()["files"][relative]:
        raise ValueError("Shared training file differs from the original release")
    return path


def verify_game_block(path):
    """Recheck the raw game digest after copying and at every public verification."""
    if digest(path)!=trigger()["files"][FIRST]:
        raise ValueError("First games must be byte-identical to the probability player's")


def first_searches(path):
    """Stop at the first other block. Never add later training answers to the shared prefix."""
    for row in read_lines(path):
        if row["key"][0]!="1":
            break
        yield row


def search_digest(path):
    """Bind the complete ordered first search transcript, even the unplayed leaves."""
    from hashlib import sha256

    from .records import encoded

    signature = sha256()
    for row in first_searches(path):
        signature.update((encoded(row)+"\n").encode("utf-8"))
    return signature.hexdigest()


def verify_replay(raw,trees,signature):
    """Audit the shared searches and count exposure for the actual training samples."""
    from .az_replay import pool

    verify_game_block(raw/FIRST)
    parent = trigger()
    if trees["1"]!=parent["tree_replay"]["1"] or signature!=parent["shared_prefix_sha256"]:
        raise ValueError("Replayed first-block trees differ from the probability player's")
    report = {}
    for b in range(1,SOLVER["blocks"]+1):
        ids = read_json(raw/"blocks"/f"{b:02d}.selection.json")
        report[str(b)] = az_terminal.counts(pool(raw,b),ids)
    if PROJECTED.exists() and report["1"]!=read_json(PROJECTED)["sample"]:
        raise ValueError("Different training exposure than the first-block check")
    return report


def preview(folder):
    """Compare training and independent loss reconstruction without creating a real job."""
    import shutil
    from dataclasses import asdict

    import numpy as np

    from . import audit, az_first, az_replay
    from .az_model import specification
    from .rollout import samples

    # The first block was published before the protocol change and before the primary match.
    ref = read_json(az_first.path(NAME))
    info = ref["training"]["blocks"][0]
    spec = specification(TERMINAL_RUN)
    if digest(folder/FIRST)!=info["raw_sha256"] or ref["training"]["run_id"]!=NAME:
        raise ValueError("Wrong source for CPU replay")
    games = list(read_lines(folder/FIRST))
    n = info["examples"]
    order = az_replay.draw(games,n,spec.job.seed,1,TERMINAL_RUN)
    sample = az_terminal.counts(games,order)
    first = az_terminal.focused_count(n,1)
    focus = az_terminal.counts(games,order[:first])
    training = samples(games,order,"pure",terminal=True)
    with TemporaryDirectory() as tmp:
        raw = Path(tmp)
        (raw/"blocks").mkdir()
        shutil.copyfile(folder/FIRST,raw/FIRST)
        selection = raw/"blocks"/"01.selection.json"
        write_json(raw/"config.json",asdict(spec))
        write_json(selection,order)
        signature = digest(selection)
        independent = audit.examples(raw,1,dict(info,selection_sha256=signature))
    for a,b in zip(training,independent,strict=True):
        if (any(a[k]!=b[k] for k in ("id","prompt","outcome")) or
                not np.array_equal(a["legal"],b["legal"]) or not np.array_equal(a["target"],b["target"])):
            raise ValueError("Independent target mismatch")
    return {"source":NAME,"run":TERMINAL_RUN,"sha256":info["raw_sha256"],
            "selection_sha256":signature,"sample":sample,"focus":focus,"distinct":len(set(order)),
            "checks":len(independent),"examples":order,"training":False}


def note(data):
    """Report the pre-match, model-free check separately from all learned results."""
    d,f = data["sample"],data["focus"]
    if (data["source"]!=NAME or data["run"]!=TERMINAL_RUN or data["training"] is not False
            or data["checks"]!=len(data["examples"]) or len(set(data["examples"]))!=data["distinct"]
            or d["positions"]!=d["eligible"]+d["no_alternative"]+d["missed_win"]
            or d["draws"]!=data["checks"] or d["draws"]!=d["draw_wins"]+d["draw_losses"]+d["draw_ties"]
            or f["draws"]!=az_terminal.focused_count(d["draws"],1)
            or not 0<=d["changed"]<=d["eligible"] or not 0<=d["affected_draws"]<=d["draws"]):
        raise ValueError("Inconsistent terminal preview")
    return (f"CPU check on the primary player’s first {d['positions']} positions. "
            f"{d['changed']} policy targets would change. At {d['reply']} positions, search tried a "
            f"pass that would allow the opponent to win by passing. At {d['loss']} others a second pass "
            f"would lose, and at {d['win']} it would win. The two checks agreed on all {data['checks']} sampled "
            f"positions, including repeats. This check made no network updates and measured no wins.")


def detail(d):
    """Distinguish changes across positions from changes in the sample consumed by AdamW."""
    return (f"Of {d['positions']:,} positions, {d['eligible']:,} were eligible and {d['focused']:,} fit the "
            f"focus rule. {d['missed_win']:,} winning passes were unvisited. {d['no_alternative']:,} losing "
            f"passes had no visited alternative. The correction affected {d['affected_draws']:,} of "
            f"{d['draws']:,} draws with replacement. Mover outcomes among those {d['draws']:,} draws "
            f"were {d['draw_wins']:,} wins, {d['draw_ties']:,} ties and {d['draw_losses']:,} losses.")
