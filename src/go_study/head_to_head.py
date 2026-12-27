"""One exploratory start-versus-final comparison. See reports/reviews/16-head-to-head.md.

Use the same evaluation code on both sides, with an isolated cursor and held-out
development openings. This cannot enter an endpoint or promote a checkpoint.
"""
from dataclasses import asdict, replace

from .evaluation import Evaluator, audit_match, overlap
from .openings import bank
from .records import Journal, now, read_json, read_lines, write_json, write_lines
from .registry import DATA, DESIGN, LOCAL, RESULTS, digest, stable_seed
from .rollout import record
from .search import choose
from .training import Workspace
from .value_check import PILOT

NAME = PILOT.run_id.replace("dev-pilot-","dev-pair-")
ARCHIVE = "head-to-head.jsonl.zst"
RESULT = RESULTS/"checks"/"head-to-head.json"
MODES = ("puct","direct")


def batches(size):
    """Use ranks two to five within each depth. Rank one belongs to the main pilot."""
    ev = DESIGN["evaluation"]
    _,dev = bank(size)
    openings = [h for i,h in enumerate(dev) if 1<=i%ev["per_length"]<=4]
    return [(mode,[{"opponent":"start","opening_id":i,"opening":list(h),"color":side,"size":size,
                    "match_seed":stable_seed(NAME,size,h,side)} for i,h in enumerate(openings)])
            for mode in MODES for side in (1,-1)]


class InitialPlayer:
    """Supply the starting network through the existing opponent interface."""

    def __init__(self,actor,trials):
        self.actor,self.trials = actor,trials

    def play(self,name,states,seeds):
        if name!="start":
            raise ValueError("Unexpected checkpoint opponent")
        choices = choose(states,self.actor.predict,seeds,self.mode,train=False,trials=self.trials)
        return [(d.move,record(d,s)) for d,s in zip(choices,states,strict=True)]


def play_matches(spec,space,log,initial,final,weights):
    """Store the same partial and completed game checkpoints as the primary evaluation."""
    plan = batches(spec.size)
    if (spec.job.run_id!=NAME or not spec.job.pilot or set(weights)!={"start","final"}
            or weights["start"]==weights["final"] or any(len(rows)>spec.parallel for _,rows in plan)):
        raise ValueError("Invalid head-to-head identity")
    bot = InitialPlayer(initial,spec.trials)
    evaluator = Evaluator(spec,final,bot,log,space)
    evaluator.scheduled = sum(len(rows) for _,rows in plan)
    identity = {"spec":asdict(spec),"weights":weights,"pairs":plan[0][1]+plan[1][1],"modes":list(MODES)}
    if evaluator.header.exists() and read_json(evaluator.header)!=identity:
        raise ValueError("Changed head-to-head inputs")
    write_json(evaluator.header,identity)
    saved = []
    for mode,group in plan:
        bot.mode = mode
        evaluator.batch(group,mode,"final",lambda event:None)
        saved.append(evaluator.folder/f"{evaluator.batch_id:05d}.jsonl.zst")
    write_lines(space.raw/ARCHIVE,(g for path in saved for g in read_lines(path)))


def audit(spec,games):
    """Verify every action, including moves by the initial player, then retain portable replays."""
    rows = []
    expected = ((i,mode,g) for i,(mode,group) in enumerate(batches(spec.size),1) for g in group)
    for (i,mode,g),game in zip(expected,games,strict=True):
        fields = dict(g,mode=mode,batch=i,run_id=NAME,checkpoint="final",
                      trials=spec.trials if mode=="puct" else 0)
        if any(game[k]!=v for k,v in fields.items()):
            raise ValueError("Unpaired or reordered comparison")
        audit_match(game)
        rows.append({k:game[k] for k in ("mode","opening_id","color","moves","points","margin")})
    return rows


def summarize(rows,excluded):
    """One result per pairing. All points belong to the final checkpoint."""
    result = {}
    for mode in MODES:
        games = [g for g in rows if g["mode"]==mode and g["opening_id"] not in excluded]
        black,white = ([g for g in games if g["color"]==s] for s in (1,-1))
        if (len(black)+len(white)!=len(games) or len({g["opening_id"] for g in black})!=len(black)
                or [g["opening_id"] for g in black]!=[g["opening_id"] for g in white]):
            raise ValueError("Missing or repeated color pair")
        points = [g["points"] for g in games]
        result[mode] = {"games":len(games),"points":sum(points),"wins":points.count(1),
                        "draws":points.count(.5),"losses":points.count(0),
                        "black":sum(g["points"] for g in black),"white":sum(g["points"] for g in white),
                        "score":100*sum(points)/len(games) if games else None}
    return result


def source():
    """Only the fully evaluated pilot's two published exports are eligible."""
    from .study_lock import development_spec

    r = read_json(RESULTS/"runs"/f"{PILOT.run_id}.json")
    cfg = r["config"]
    original = development_spec("main",cfg["size"],cfg["volume"])
    if asdict(original)!=cfg or not r.get("evaluation"):
        raise ValueError("Expected the evaluated post-trained pilot")
    spec = replace(original,job=replace(PILOT,run_id=NAME))
    weights = {k:r["reload"]["exports"][k] for k in ("start","final")}
    if weights!=r["evaluation"]["identity"]["weights"] or len(set(weights.values()))!=2:
        raise ValueError("Mismatched checkpoint pair")
    return spec,weights,r["training"]["blocks"]


def reconstruct(folder):
    """Recompute the supplementary outcomes and any overlap from a local or public directory."""
    spec,weights,blocks = source()
    histories = [tuple(g["opening"]) for g in batches(spec.size)[0][1]]
    files = [folder/"blocks"/f"{b['block']:02d}.jsonl.zst" for b in blocks]
    if len(files)!=spec.blocks or any(digest(f)!=b["raw_sha256"] for f,b in zip(files,blocks,strict=True)):
        raise ValueError("Pilot training archive differs")
    shared = overlap((g for f in files for g in read_lines(f)),histories)
    rows = audit(spec,read_lines(folder/ARCHIVE))
    return {"id":NAME,"source":PILOT.run_id,"weights":weights,"size":spec.size,"trials":spec.trials,
            "sha256":digest(folder/ARCHIVE),"games":rows,"overlap":shared,
            "scores":summarize(rows,[]),"sensitivity":summarize(rows,shared["families"])}


def verify(folder):
    """The CPU verifier also checks opening selection and the unchanged original match weights."""
    saved = read_json(RESULT)
    rebuilt = reconstruct(folder or LOCAL/PILOT.run_id)
    if any(saved[k]!=v for k,v in rebuilt.items()):
        raise ValueError("Published head-to-head comparison differs")
    return rebuilt["scores"]


def run():
    """Fresh, independent players. Neither network can train or swap weights during these games."""
    from .model import Player
    from .phases import require_release

    if RESULT.exists():
        raise RuntimeError("Comparison already complete. Use head-to-head without --play to verify.")
    revision = require_release("evaluated-"+PILOT.run_id)["github"]
    spec,weights,_ = source()
    original = Workspace.for_job(PILOT)
    space = Workspace(original.raw,DATA/"runs"/NAME)
    with Journal(NAME+"-evaluation") as log:
        log.emit("starting",phase="evaluation",settings=asdict(spec),revision=revision,weights=weights)
        actors = {}
        for checkpoint,sha in weights.items():
            path = original.weights(checkpoint)
            if digest(path)!=sha:
                raise ValueError("Unpublished export")
            log.emit("loading",stage="Loading "+checkpoint,sha256=sha)
            actors[checkpoint] = Player(PILOT,spec.size,log)
            actors[checkpoint].reload(path)
        play_matches(spec,space,log,actors["start"],actors["final"],weights)
        result = reconstruct(space.raw)
        write_json(RESULT,dict(result,at=now(),revision=revision,resources=log.meter.sample()))
        log.emit("complete",games=len(result["games"]),scores=result["scores"])
