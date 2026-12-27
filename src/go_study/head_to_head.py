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


def batches(size,offset=1,stream=NAME):
    """Keep the original ranks and random streams by default. See reviews/17-recovery-matches.md."""
    ev = DESIGN["evaluation"]
    _,dev = bank(size)
    if offset not in (1,5,9):
        raise ValueError("Unsanctioned opening block")
    openings = [h for i,h in enumerate(dev) if offset<=i%ev["per_length"]<offset+4]
    return [(mode,[{"opponent":"start","opening_id":i,"opening":list(h),"color":side,"size":size,
                    "match_seed":stable_seed(stream,size,h,side)} for i,h in enumerate(openings)])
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


def play_matches(spec,space,log,initial,final,weights,*,plan=None,checkpoint="final",archive=ARCHIVE):
    """Store the same partial and completed game checkpoints as the primary evaluation."""
    if plan is None:
        if spec.job.run_id!=NAME:
            raise ValueError("Wrong pilot")
        plan = batches(spec.size)
    if (not spec.job.pilot or checkpoint not in ("first","final") or set(weights)!={"start",checkpoint}
            or weights["start"]==weights[checkpoint] or any(len(rows)>spec.parallel for _,rows in plan)):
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
        evaluator.batch(group,mode,checkpoint,lambda event:None)
        saved.append(evaluator.folder/f"{evaluator.batch_id:05d}.jsonl.zst")
    write_lines(space.raw/archive,(g for path in saved for g in read_lines(path)))


def audit(spec,games,*,plan=None,checkpoint="final"):
    """Verify every action, including moves by the initial player, then retain portable replays."""
    rows = []
    if plan is None:
        if spec.job.run_id!=NAME:
            raise ValueError("Wrong pilot")
        plan = batches(spec.size)
    expected = ((i,mode,g) for i,(mode,group) in enumerate(plan,1) for g in group)
    for (i,mode,g),game in zip(expected,games,strict=True):
        fields = dict(g,mode=mode,batch=i,run_id=spec.job.run_id,checkpoint=checkpoint,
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
    return replay_pair(folder,spec,weights,blocks,PILOT,batches(spec.size),"final",ARCHIVE)


def replay_pair(folder,spec,weights,blocks,player,plan,checkpoint,archive):
    """Only games used through the chosen export count as training exposure."""
    histories = [tuple(g["opening"]) for g in plan[0][1]]
    files = [folder/"blocks"/f"{b['block']:02d}.jsonl.zst" for b in blocks]
    count = 1 if checkpoint=="first" else spec.blocks
    if len(files)!=count or any(digest(f)!=b["raw_sha256"] for f,b in zip(files,blocks,strict=True)):
        raise ValueError("Pilot training archive differs")
    shared = overlap((g for f in files for g in read_lines(f)),histories)
    rows = audit(spec,read_lines(folder/archive),plan=plan,checkpoint=checkpoint)
    return {"id":spec.job.run_id,"source":player.run_id,"weights":weights,"size":spec.size,"trials":spec.trials,
            "sha256":digest(folder/archive),"games":rows,"overlap":shared,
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
    from .phases import require_release

    if RESULT.exists():
        raise RuntimeError("Comparison already complete. Use head-to-head without --play to verify.")
    revision = require_release("evaluated-"+PILOT.run_id)["github"]
    spec,weights,blocks = source()
    run_pair(revision,RESULT,spec,weights,blocks,PILOT,batches(spec.size),"final",ARCHIVE)


def run_pair(revision,path,spec,weights,blocks,player,plan,selected,archive):
    """Two fresh players, isolated match cursors and an audit of every recorded game before release."""
    from .model import Player

    original = Workspace.for_job(player)
    space = Workspace(original.raw,DATA/"runs"/spec.job.run_id)
    with Journal(spec.job.run_id+"-evaluation") as log:
        log.emit("starting",phase="evaluation",settings=asdict(spec),revision=revision,weights=weights)
        actors = {}
        for checkpoint,sha in weights.items():
            export = original.weights(checkpoint)
            if digest(export)!=sha:
                raise ValueError("Unpublished export")
            log.emit("loading",stage="Loading "+checkpoint,sha256=sha)
            actors[checkpoint] = Player(player,spec.size,log)
            actors[checkpoint].reload(export)
        play_matches(spec,space,log,actors["start"],actors[selected],weights,
                     plan=plan,checkpoint=selected,archive=archive)
        result = replay_pair(space.raw,spec,weights,blocks,player,plan,selected,archive)
        write_json(path,dict(result,at=now(),revision=revision,resources=log.meter.sample()))
        log.emit("complete",games=len(result["games"]),scores=result["scores"])
