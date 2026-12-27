"""Public phases, state checks and model-free rehearsal of the complete game loop."""
import gc
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import study_lock
from .calibration import budget, development, synchronize
from .evaluation import Evaluator, Opponents
from .go import State, coordinate, replay
from .katago import Engine
from .records import Journal, now, read_json, read_lines, write_json
from .registry import DATA, DESIGN, ROOT, Job, digest, jobs, next_job, stable_seed
from .search import choose
from .study_lock import LOCK, TOLERANCE, timing_job
from .throughput import selection
from .training import Runner, Spec, Workspace

RECEIPT = DATA/"releases"/"latest.json"


def git_revision():
    """The issuing tree must match the released source at the beginning of each new stage."""
    if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
        raise RuntimeError("The study tree has unpublished changes")
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()


def require_release(stage=None,receipt=RECEIPT,sha=None):
    """Match the current code, public deployment and successful public Hub verification."""
    if not receipt.exists():
        raise RuntimeError("Publish and verify the preflight release before model calls")
    record = read_json(receipt)
    sha = sha or git_revision()
    if (not record.get("verified") or record.get("github") != sha or record.get("pages") != sha
            or not record.get("hub") or (stage and stage!=record["stage"])):
        raise RuntimeError(f"Unverified release for {stage or 'current tree'} at {sha}")
    return record


def load_spec(folder):
    """Rebuild immutable inputs from recorded configuration, never from untracked CLI overrides."""
    config = read_json(Path(folder)/"config.json")
    return Spec(job=Job(**config.pop("job")), **config)


def timed(locate=Workspace.for_job):
    """Only times and training counts enter the decision. Never consult win rates or predictions."""
    data = {}
    for n in DESIGN["calibration"]["boards"]:
        file = locate(timing_job(n)).raw/"training.json"
        if file.exists():
            data[n] = [{k:row[k] for k in ("seconds","examples")} for row in read_json(file)["blocks"]]
    return data


def pilot_spec(stage,locate=Workspace.for_job):
    """First run MCTS on the post-trained checkpoint. Always restart the main pilot from fresh weights."""
    cfg = DESIGN["calibration"]
    data = timed(locate)
    choice = budget(data)
    if stage=="time" and choice is None:
        n = next(n for n in cfg["boards"] if n not in data)
        return Spec(timing_job(n),n,0,blocks=cfg["groups"],parallel=cfg["games"])
    if stage=="time" or not choice:
        raise ValueError("Wrong pilot stage for available timing data")
    return study_lock.development_spec(stage,*choice)


def study_spec():
    """Select precisely one registered run after the public lock and preceding peer review."""
    if not LOCK.exists():
        raise RuntimeError("The study protocol is not yet locked")
    lock = study_lock.verify()
    completed = set()
    for job in jobs():
        review = study_lock.REVIEWS/f"{job.run_id}.md"
        if (review.is_file() and study_lock.published(RECEIPT.parent,"trained-"+job.run_id)
                and study_lock.published(RECEIPT.parent,"evaluated-"+job.run_id)):
            completed.add(job.run_id)
    job = next_job(completed)
    if not job:
        raise RuntimeError("All study jobs are complete")
    return study_lock.experiment_spec(job,lock)


def rehearsal(folder):
    """Test the user path with a deterministic rules script and mock counter, never a Qwen checkpoint."""
    from .scripted import Scripted

    class Passing:
        def play(self,name,states,seeds):
            return [(s.pass_move,{"fixture":"always pass"}) for s in states]

    spec = Spec(development("post","A",0,"scripted"),9,64,blocks=2,parallel=10,trials=16)
    space = Workspace(folder/"results",folder/"work")
    with Journal(spec.job.run_id,root=folder/"logs") as log:
        player = Scripted()
        log.emit("loading",stage="scripted test only, all opponents pass")
        Runner(spec,player,log,space).run()
        Evaluator(spec,player,Passing(),log,space).run()
        first = next(read_lines(space.games(1)))
        checked = replay(spec.size,first["moves"])
        if checked.winner != first["winner"]:
            raise ValueError("Saved game did not replay")
        log.emit("rehearsal",label="Scripted test only",terminal=checked.done,
                 moves=[coordinate(spec.size,a) for a in checked.moves],margin=checked.margin)


def metadata(spec,player,revision):
    """Material needed to interpret, re-create and reload an exported player."""
    return {"revision":revision, "date":now(), **study_lock.software(),
            "gpu":torch.cuda.get_device_name(), "cuda":torch.version.cuda, "dtype":"bfloat16",
            "inference_graphs":player.graphs is not None,
            "parameters":sum(p.numel() for p in player.parameters()),
            "trainable":{k:p.numel() for k,p in player.learnable().items()},
            "checkpoint":DESIGN.get(spec.job.start,{"id":"random-text","architecture":DESIGN["base"]}),
            "tokens":player.codec.mapping(), "search":DESIGN["search"],"settings":asdict(spec),
            "training": DESIGN["training"]}


def warmup(spec,player,log):
    """A complete MCTS decision, with the same batch size as the timed games. No direct-play warmup."""
    states = [State(spec.size) for _ in range(spec.parallel)]
    seeds = [stable_seed(spec.job.seed,"warmup",i) for i in range(len(states))]
    choices = choose(states,player.predict,seeds,spec.job.search,train=True,trials=spec.trials)
    synchronize()
    log.emit("warmup",start=spec.job.start,search=spec.job.search,trials=spec.trials,
             size=spec.size,decisions=[c.move for c in choices])


def probe(player,spec):
    """A deterministic reload check on non-test positions after training. No score estimation."""
    states = [State(spec.size),replay(spec.size,[0,1]),replay(spec.size,[spec.size**2])]
    if spec.job.search=="alphazero":
        from .az_run import language_probe

        return language_probe(player,spec,states)
    logits,values = player.predict(states)
    seeds = [stable_seed(spec.job.seed,"reload",i) for i in range(len(states))]
    choices = choose(states,player.predict,seeds,"puct",train=False,trials=spec.trials)
    return {"prompts":[s.prompt for s in states],"logits":logits.tolist(),"values":values.tolist(),
            "search_moves":[c.move for c in choices],"visits":[c.visits.tolist() for c in choices]}


def train(spec,resume=False):
    """Run a single release unit. Publish before moving from trained model to match evaluation."""
    from .model import Player

    record = require_release()
    if spec.job.search=="alphazero":
        from .az_model import LanguagePlayer

        def create(log):
            return LanguagePlayer(spec,log)
    else:
        def create(log):
            return Player(spec.job,spec.size,log)
    if not spec.job.pilot and spec!=study_spec():
        raise ValueError("Changed registered assignment at training or resume")
    space = Workspace.for_job(spec.job)
    if (space.raw/"training.json").exists() and (space.raw/"reload.json").exists():
        raise RuntimeError("Already complete. Publish the existing export.")
    if (space.raw/"config.json").exists() != resume:
        raise RuntimeError("Use resume for existing data or select a fresh assignment")
    if resume and load_spec(space.raw)!=spec:
        raise ValueError("Changed resume configuration")
    if spec.job.arm in ("N","S"):
        from . import az_report, az_shared, az_terminal
        from .verbal import NAME, TERMINAL_RUN

        if not study_lock.published(RECEIPT.parent,"evaluated-"+NAME):
            raise RuntimeError("Publish the probability comparison before the next experiment")
        if spec.job.arm=="S":
            az_shared.trigger()
        elif (az_terminal.needed(read_json(az_report.RESULT)["evaluation"]["panels"])
              and not study_lock.published(RECEIPT.parent,"evaluated-"+TERMINAL_RUN)):
            raise RuntimeError("The failed majority requires the terminal replay experiment before digits")
    if spec.job.run_id.startswith("dev-search-"):
        from .challenges import require_search_turn

        require_search_turn(spec)
    if spec.job.pilot and spec.volume:
        prior = (timing_job(spec.size) if "pilot" in spec.job.run_id else pilot_spec("main").job)
        stage = "trained" if "pilot" in spec.job.run_id else "evaluated"
        if not study_lock.published(RECEIPT.parent,f"{stage}-{prior.run_id}"):
            raise RuntimeError("Publish the previous phase before continuing")
    with Journal(spec.job.run_id) as log:
        log.emit("starting",phase="training",settings=asdict(spec),revision=record["github"])
        player = create(log)
        enabled = selection(spec)
        if resume and read_json(space.raw/"model.json").get("inference_graphs",False)!=enabled:
            raise ValueError("Changed inference backend during recovery")
        if enabled:
            player.graphs = player.new_graphs(spec.parallel)
        if not resume:
            info = metadata(spec,player,record["github"])
            if spec.job.search=="alphazero":
                from .verbal import CFG, settings

                info.update(language=settings(spec.job.run_id),outcome_ids=player.codec.outcomes,
                            search={k:CFG[k] for k in ("noise_fraction","dirichlet_alpha","pb_init",
                                                      "pb_base","sampling_moves","trials")},
                            training={"optimizer":CFG["optimizer"],"learning_rate":DESIGN["training"]["adapter_lr"],
                                      **{k:DESIGN["training"][k] for k in ("rank","alpha","batch","targets","dropout",
                                                                          "adam_betas","epsilon","weight_decay")}})
            write_json(space.raw/"model.json",info)
        if not spec.volume:
            warmup(spec,player,log)
        teacher = instructor = None
        if spec.job.block_one!="pure":
            from .expert import Instructor

            teacher = Engine("teacher",spec.size,log,read_json(LOCK)["backend"])
            instructor = Instructor(teacher)
        try:
            if not (space.raw/"training.json").exists():
                Runner(spec,player,log,space,instructor).run()
            else:
                player.reload(space.weights("final"))
        finally:
            if teacher:
                teacher.close()
        if not spec.volume:
            # Decide board size before looking at outcomes. Only the blinded fields enter budget().
            rates = timed()
            write_json(space.raw/"calibration.json",{"groups":rates,"choice":budget(rates)})
        expected = probe(player,spec)
        del player
        gc.collect()
        torch.cuda.empty_cache()
        reloaded = create(log)
        reloaded.reload(space.weights("final"))
        observed = probe(reloaded,spec)
        if spec.job.search=="alphazero":
            from .public_player import compare_probe

            compare_probe(expected,observed)
        for key in ("logits","values"):
            np.testing.assert_allclose(observed[key],expected[key],**TOLERANCE)
        if expected["search_moves"]!=observed["search_moves"] or expected["visits"]!=observed["visits"]:
            raise ValueError("Different legal predictions on fresh reload")
        exports = {k:digest(space.weights(k)) for k in ("start","first","final") if space.weights(k).exists()}
        write_json(space.raw/"reload.json",{"matched":True,**TOLERANCE,"exports":exports,
                                             "example":observed})
        log.emit("verified",stage="training",exports=exports)


def evaluate(spec,backend="cuda"):
    """Permit pilot or locked study matches only after publishing this run's training files."""
    from .model import Player

    job = spec.job
    require_release("trained-"+job.run_id)
    if not spec.volume:
        raise RuntimeError("Calibration is timing-only")
    if not job.pilot and (spec!=study_spec() or backend!=read_json(LOCK)["backend"]):
        raise ValueError("Changed registered assignment or evaluation backend")
    space = Workspace.for_job(job)
    if (space.raw/"evaluation.json").exists():
        raise RuntimeError("Publish the completed evaluation")
    for name,expected in read_json(space.raw/"reload.json")["exports"].items():
        if digest(space.weights(name))!=expected:
            raise RuntimeError("Unpublished weights")
    with Journal(job.run_id+"-evaluation") as log:
        log.emit("starting",phase="evaluation",settings=asdict(spec))
        player = Player(job,spec.size,log)
        if read_json(space.raw/"model.json").get("inference_graphs",False):
            player.graphs = player.new_graphs(spec.parallel)
        with Opponents(Engine("evaluation",spec.size,log,backend)) as bots:
            Evaluator(spec,player,bots,log,space).run()
