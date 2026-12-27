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
