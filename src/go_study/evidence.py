"""Check raw files without an actor and freeze a small, public record for deterministic reports."""
import json
import re
from collections import Counter
from statistics import mean

import numpy as np

from .analysis import aggregate, gains
from .evaluation import audit_match, matches, openings, overlap, stages
from .go import State, coordinate, verify_replay
from .records import read_json, read_lines, write_json
from .registry import LOCAL, RESULTS, digest
from .rollout import samples, select_games


def validation(path):
    """Extract portable node IDs, elapsed seconds and counts. Keep machine paths out of publications."""
    text = path.read_text(encoding="utf-8")
    tests = re.findall(r"^(tests/[^\n]+?) PASSED",text,re.MULTILINE)
    # pytest adds a timedelta once the session lasts a minute. Only the last line can certify it.
    # https://github.com/pytest-dev/pytest/blob/main/src/_pytest/terminal.py#L1600-L1606
    elapsed = r"(\d+(?:\.\d+)?)s(?: \((?:\d+ days?, )?\d+:\d\d:\d\d\))?"
    final = re.search(r"^=+ (\d+) passed in "+elapsed+r" =+\Z",text.rstrip(),re.MULTILINE)
    if final is None or int(final[1]) != len(tests) or len(tests)!=len(set(tests)):
        raise ValueError("Expected a complete pytest -v transcript")
    return {"passed":len(tests),"seconds":float(final[2]),"tests":tests}


def frames(game):
    """Convert one actual trajectory to portable states including captures and exact next actions."""
    size = game["size"]
    s, states = State(size), []
    for move,d in zip(game["moves"],game["decisions"],strict=True):
        frame = {"board":s.rows,"prompt":s.prompt,"turn":s.turn,"move":move,
                 "action":coordinate(size,move),"visits":d.get("visits"),
                 "policy":d.get("policy"),"target":d["target"],"value":d.get("value"),
                 "source":d["source"],"reward":s.turn*game["winner"]}
        states.append(frame)
        s = s.play(move)
    states.append({"board":s.rows,"turn":s.turn,"action":"End","source":"referee"})
    if s.margin != game["margin"] or s.winner!=game["winner"]:
        raise ValueError("Bad final position")
    return {"size":size,"id":game["id"],"states":states,"moves":game["moves"],
            "margin":s.margin,"winner":s.winner,"search":game["search"]}


def audit_blocks(spec,space,summary):
    """Recount selection, actor age, target source, simulation counts, rewards and score agreement."""
    if len(summary["blocks"]) != spec.blocks or summary["updates"]!=len(summary["metrics"]):
        raise ValueError("Incomplete run")
    recomputed = []
    for b,block in enumerate(summary["blocks"],1):
        source = spec.job.block_one if b==1 else "pure"
        if (block["raw_sha256"]!=digest(space.games(b)) or block["selection_sha256"]!=digest(space.selected(b))
                or block["source"]!=source or block["block"]!=b):
            raise ValueError("Block mismatch")
        games = list(read_lines(space.games(b)))
        ids = read_json(space.selected(b))
        if ids!=select_games(games,len(ids),spec.job.seed,b):
            raise ValueError("Unexpected selection")
        rows = samples(games,ids,source)
        rewards = Counter(r["outcome"] for r in rows)
        positions = sum(len(g["moves"]) for g in games)
        if (positions!=block["positions"] or len(ids)!=block["examples"] or len(games)!=block["games"]
                or len(ids)!=(spec.volume or positions//64*64) or len({g["id"] for g in games})!=len(games)):
            raise ValueError("Unreconciled game or example counts")
        passes = roots = unique = short = 0
        wins = Counter()
        for game in games:
            if game["size"]!=spec.size or game["margin"]!=verify_replay(spec.size,game["moves"]):
                raise ValueError("Inconsistent terminal state")
            wins[game["winner"]] += 1
            passes += game["moves"].count(spec.size**2)
            short += len(game["moves"])==2
            if source=="pure":
                if game["actor_block"]!=b-1 or game["search"]!=spec.job.search:
                    raise ValueError("Actor age or search mismatch")
                for move,d in zip(game["moves"],game["decisions"],strict=True):
                    visits = np.asarray(d["visits"])
                    support = set(np.flatnonzero(visits))
                    if (d["source"]!="pure" or "teacher" in d or visits.sum()!=spec.trials
                            or (visits<0).any() or move not in support or not support.issubset(d["legal"])):
                        raise ValueError("Invalid self-play visits or provenance")
                    unique += len(support)
                    roots += 1
        recomputed.append({**block, "black":wins[1],"white":wins[-1],"draws":wins[0],"passes":passes,
                           "two_pass_games":short, "mean_length":positions/len(games),
                           "mean_visited":unique/roots if roots else None,
                           "positive":rewards[1],"negative":rewards[-1],"zero":rewards[0],
                           "mean_reward":mean(r["outcome"] for r in rows) if rows else None})
    if (sum(x["examples"] for x in recomputed)!=summary["examples"]
            or summary["examples"]!=64*summary["updates"]):
        raise ValueError("Wrong optimizer budget")
    return recomputed


def audit_evaluation(spec,space,notes=None):
    """One streaming pass over raw match data. Reconstruct the panels against their planned identities."""
    saved = read_json(space.raw/"evaluation.json")
    path = space.raw/"matches.jsonl.zst"
    if digest(path) != saved["matches_sha256"]:
        raise ValueError("Match file checksum")
    histories = openings(spec)
    source = (g for p in sorted((space.raw/"blocks").glob("*.jsonl.zst")) for g in read_lines(p))
    audit = overlap(source,histories)
    if (audit!=saved["overlap"] or saved["identity"]["openings"]!=[list(h) for h in histories]
            or saved["run_id"]!=spec.job.run_id):
        raise ValueError("Mismatched openings, run or exclusions")
    games = iter(read_lines(path))
    count = 0
    scores,excluded = {},{}
    for mode,name in stages(spec.job):
        plan = matches(spec,name)
        rows = []
        for planned in plan:
            game = next(games,None)
            if not game or any(game[k]!=v for k,v in planned.items()):
                raise ValueError("Missing or reordered match")
            audit_match(game,verify_opponents=not spec.job.run_id.startswith("dev-scripted-"))
            if ((game["mode"],game["checkpoint"],game["run_id"])!=(mode,name,spec.job.run_id)
                    or game["trials"]!=(spec.trials if mode=="puct" else 0)):
                raise ValueError("Wrong match order or simulation count")
            if notes is not None:
                from .paired_play import note_game

                note_game(notes,game)
            rows.append({k:v for k,v in game.items() if k!="decisions"})
        scores.setdefault(mode,{})[name] = aggregate(rows,plan)
        excluded.setdefault(mode,{})[name] = aggregate(rows,plan,audit["families"])
        count += len(rows)
    for result,primary,change in ((scores,"scores","gains"),(excluded,"sensitivity","sensitivity_gains")):
        deltas = {mode:gains(row["start"]["panels"],row["final"]["panels"]) for mode,row in result.items()}
        if result!=saved[primary] or deltas!=saved[change]:
            raise ValueError("Cannot reconstruct match statistics")
    if next(games,None) is not None or saved["scheduled"]!=count or saved["executed"]!=count:
        raise ValueError("Extra or missing matches")
    return saved


def fixture(folder,transcript,revision):
    """Archive one deterministic, explicitly labeled engineering test for previewing the interface."""
    from .phases import load_spec
    from .training import Workspace

    space = Workspace(folder/"results",folder/"work")
    spec = load_spec(space.raw)
    if "scripted" not in spec.job.run_id:
        raise ValueError("Use only a mock run for the fixture")
    summary = read_json(space.raw/"training.json")
    blocks = audit_blocks(spec,space,summary)
    audit_evaluation(spec,space)
    game = next(read_lines(space.games(1)))
    journal = [x for f in sorted((folder/"logs"/spec.job.run_id).glob("*.zst")) for x in read_lines(f)]
    terminal = [json.loads(line) for line in folder.with_suffix(".log").read_text(encoding="utf-8").splitlines()]
    if journal!=terminal or journal[-1]["event"]!="rehearsal":
        raise ValueError("Rehearsal log differs from terminal")
    data = {"kind":"scripted","label":"Scripted rehearsal","revision":revision,
            "at":journal[-1]["at"],"events":len(journal),"tests":validation(transcript),
            "config":as_dict_without_job(spec),"blocks":blocks,"game":game}
    write_json(RESULTS/"rehearsal.json",data)


def as_dict_without_job(spec):
    """A synthetic post-A job template must not be mistaken for an actual checkpoint."""
    return {k:getattr(spec,k) for k in ("size","volume","parallel","trials","blocks")}


def freeze(run):
    """Commit a compact record. Keep the much larger complete trajectories in the public dataset."""
    from .audit import audit
    from .phases import load_spec
    from .training import Workspace

    spec = load_spec(LOCAL/run)
    if spec.job.run_id!=run or "scripted" in run:
        raise ValueError("Cannot release this ID")
    space = Workspace.for_job(spec.job)
    train = read_json(space.raw/"training.json")
    train["blocks"] = audit_blocks(spec,space,train)
    verified = read_json(space.raw/"reload.json")
    for checkpoint,sha in verified["exports"].items():
        if digest(space.weights(checkpoint)) != sha:
            raise ValueError("Model changed since reload")
    if not verified["matched"]:
        raise ValueError("Unverified model")
    example = next(read_lines(space.games(spec.blocks)))
    record = {"config":read_json(space.raw/"config.json"),"training":train,"reload":verified,
              "model":read_json(space.raw/"model.json"),"example":example}
    record["audit"] = audit(space,record)
    if run.startswith("dev-search-"):
        from .gumbel_audit import comparison

        record["matched_search"] = comparison(spec,record,LOCAL)
    for key in ("calibration","teacher"):
        if (space.raw/f"{key}.json").exists():
            record[key] = read_json(space.raw/f"{key}.json")
    if (space.raw/"evaluation.json").exists():
        from .paired_play import check

        record["paired"] = {}
        record["evaluation"] = audit_evaluation(spec,space,record["paired"])
        check(record["paired"],record["config"],record["evaluation"],verified["exports"])
    write_json(RESULTS/"runs"/f"{run}.json",record)
