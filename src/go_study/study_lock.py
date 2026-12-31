"""Freeze the pilot decisions and their provenance before launching any registered seed.

The choices are mechanical except for explicitly documented development repairs.
See reports/preregistration.md#pilot-and-final-lock and https://neurips.cc/public/guides/PaperChecklist .
"""
import platform
from dataclasses import asdict
from importlib.metadata import version

from .calibration import budget, development
from .evaluation import matches, openings, stages
from .expert import DIVERSE_PLIES
from .go import KOMI
from .katago import Engine
from .openings import bank
from .records import now, read_json, write_json
from .registry import DATA, DESIGN, LOCAL, RESULTS, ROOT, digest, jobs
from .training import BATCH, Spec

STAGES = ("main","base-A","post-H","post-B","post-X")
LOCK = RESULTS/"lock.json"
RELEASES = DATA/"releases"
REVIEWS = ROOT/"reports/reviews"
PACKAGES = ("torch","transformers","peft","tokenizers","bitsandbytes","numpy","sgfmill","safetensors")
TOLERANCE = {"atol":1e-5,"rtol":1e-5}


def software():
    """Import package metadata only. https://docs.python.org/3.12/library/importlib.metadata.html"""
    return {"python":platform.python_version(),"packages":{name:version(name) for name in PACKAGES}}


def timing_job(size):
    return development("post","A",0,f"timing{size}")


def development_spec(stage,size,volume):
    """Only the main development player runs the full schedule. All later controls start over."""
    if stage=="main":
        return Spec(development("post","A",1,"pilot"),size,volume)
    # Optional interventions mirror the *first* block of an already released player.
    # Neither is a study job or a prerequisite for the original study lock.
    if stage in ("search-post","search-base"):
        start = stage.removeprefix("search-")
        index = 1 if start=="post" else 2
        return Spec(development(start,"G",index,"search"),size,volume,blocks=1)
    start,arm = stage.split("-")
    if (start,arm) not in {(x.start,x.arm) for x in jobs() if x.block_one=="pure"}:
        raise ValueError("No expert or unregistered pilot")
    return Spec(development(start,arm,2,"control"),size,volume if stage=="base-A" else 128,
                blocks=1,micro=1 if arm=="X" else 4)


def development_plan(size,volume):
    """The pilot measurements required by the design. Additional exploratory runs stay separate."""
    return {stage:development_spec(stage,size,volume) for stage in STAGES}


def published(folder,key):
    """A receipt for the right phase must show the same public source and Pages deployment."""
    path = folder/f"{key}.json"
    if not path.is_file():
        return False
    r = read_json(path)
    return bool(r.get("stage")==key and r.get("verified") is True and r.get("hub")
                and r.get("github") and r["github"]==r.get("pages"))


def calibration(results):
    """Recompute the original throughput rule from measured blocks, never from a match outcome."""
    by_size = {}
    for size in DESIGN["calibration"]["boards"]:
        run = timing_job(size).run_id
        path = results/"runs"/f"{run}.json"
        if not path.exists():
            return None,by_size
        r = read_json(path)
        by_size[size] = [{k:x[k] for k in ("seconds","examples")} for x in r["training"]["blocks"]]
        choice = budget(by_size)
        if (r["training"]["run_id"]!=run or r["config"]["size"]!=size or r["config"]["volume"]
                or r["config"]["job"]!=asdict(timing_job(size)) or "evaluation" in r
                or r["calibration"]["groups"]!={str(k):v for k,v in by_size.items()}
                or r["calibration"]["choice"]!=(list(choice) if choice else None)):
            raise ValueError("Timing evidence differs from the original calibration")
        if choice:
            return choice,by_size
    raise ValueError("No usable timing decision")


def validate_case(spec,r,backend):
    """Training volume, actual starts and completeness are checks. Performance is never a gate."""
    m,t,e = r["model"],r["training"],r["evaluation"]
    cfg = asdict(spec)
    n = spec.volume*spec.blocks
    count = sum(len(matches(spec,c)) for _,c in stages(spec.job))
    # Evaluator.identity includes the ordered opponent settings. Order defines the nested panels.
    identity = {"spec":cfg,"engine":Engine("evaluation",spec.size,None,backend).identity,
                "openings":[list(x) for x in openings(spec)],
                "settings":DESIGN["evaluation"]["settings"],
                "weights":{k:r["reload"]["exports"][k] for k in ("start","final")}}
    if (cfg!=r["config"] or m["settings"]!=cfg or m["checkpoint"]!=DESIGN[spec.job.start]
            or m["dtype"]!="bfloat16" or m["search"]!=DESIGN["search"] or m["training"]!=DESIGN["training"]
            or m.get("inference_graphs",False) or not r["reload"]["matched"]
            or any(r["reload"][k]!=v for k,v in TOLERANCE.items())
            or t["run_id"]!=spec.job.run_id or t["examples"]!=n or t["updates"]!=n//BATCH
            or len(t["blocks"])!=spec.blocks or any(
                b["block"]!=i or b["source"]!="pure" or b["examples"]!=spec.volume or b["seconds"]<=0
                for i,b in enumerate(t["blocks"],1))
            or e["executed"]!=count or e["scheduled"]!=count or e["run_id"]!=spec.job.run_id
            or e["identity"]!=identity or e["seconds"]<=0):
        raise ValueError(f"Incomplete or inconsistent development case {spec.job.run_id}")


def lock_status(results=RESULTS,receipts=RELEASES,reviews=REVIEWS):
    """Read-only readiness report. A dry check cannot write a lock or load a checkpoint."""
    choice,groups = calibration(results)
    pending = []
    if not choice:
        pending.append("complete and publish the timing decision")
    else:
        plan = development_plan(*choice)
        for rid,evaluated in [*((timing_job(n).run_id,False) for n in groups),
                              *((s.job.run_id,True) for s in plan.values())]:
            file = results/"runs"/f"{rid}.json"
            if not file.exists() or (evaluated and "evaluation" not in read_json(file)):
                pending.append(f"finish and review {rid}")
                continue
            for stage in (("trained","evaluated") if evaluated else ("trained",)):
                if not published(receipts,f"{stage}-{rid}"):
                    pending.append(f"verify the {stage} release of {rid}")
            if not (reviews/f"{rid}.md").is_file():
                pending.append(f"review {rid}")
    return {"locked":(results/"lock.json").is_file(),"ready":not pending,
            "choice":list(choice) if choice else None,"pending":pending}


def contract(size,volume,backend,offload,tokens):
    """Reconstruct comparable conditions from the registered CSV and exact source files.

    Text inputs, game transition code, search, labels, fitting and the scoring rules are bound.
    New reports, dashboards, logs and individual releases need not invalidate these invariants.
    """
    rows = jobs()
    test,_ = bank(size)
    pilot = development_spec("main",size,volume)
    files = ("analysis","bots","calibration","encoding","evaluation","expert","go","katago",
             "learning","model","openings","phases","registry","rollout","search","study_lock","training","uct")
    paths = ["uv.lock","protocol/study.toml","protocol/jobs.csv","protocol/analysis.cfg",
             "protocol/engine.toml","src/go_study/uct.cpp",*(f"src/go_study/{name}.py" for name in files)]
    return {"size":size,"komi":KOMI[size],"volume":volume,"updates_per_run":volume*pilot.blocks//BATCH,
            "parallel":pilot.parallel,"micro":{"lora":pilot.micro,"heads":pilot.micro,"full":1},
            "offload":offload,"backend":backend,"training":DESIGN["training"],"search":DESIGN["search"],
            "seeds":DESIGN["seeds"],"assignments":[r.run_id for r in rows],
            "checkpoints":{k:DESIGN[k] for k in DESIGN["order"]},"tokens":tokens,
            "optimizer":{"lora":"torch.optim.AdamW","heads":"torch.optim.AdamW",
                         "full":"bitsandbytes.optim."+("PagedAdamW8bit" if offload else "AdamW8bit")},
            "precision":{"decoder":"bfloat16","heads":"float32","lora":"float32",
                         "attention":"sdpa","cuda_graphs":False,"reload":TOLERANCE},
            "openings":{"study":[list(x) for x in test],
                        "development":[list(x) for x in openings(pilot)]},
            "evaluation":DESIGN["evaluation"],"evaluation_order":[list(x) for x in stages(rows[0])],
            "imitation_sampled_plies":DIVERSE_PLIES,
            "engine":{role:Engine(role,size,None,backend).identity for role in ("teacher","evaluation")},
            "software":software(),"source":{path:digest(ROOT/path) for path in paths}}


def require_contract(frozen,current):
    """Identify exactly which fields drifted so an amendment can describe any necessary repair."""
    changed = [key for key,v in current.items() if frozen.get(key)!=v]
    if changed:
        raise ValueError("Changed study settings: "+", ".join(changed))


def experiment_spec(job,locked):
    """All registered starts, including full updates, use the same selected example budget."""
    if job.pilot:
        raise ValueError("Development job passed to registered experiment")
    return Spec(job,locked["size"],locked["volume"],parallel=locked["parallel"],
                micro=locked["micro"][job.update],offload=locked["offload"] and job.update=="full")


def measured_contract(results=RESULTS):
    """Recreate the lock using public evidence plus installed package versions, without GPU calls."""
    choice,groups = calibration(results)
    if not choice:
        raise ValueError("No timing decision")
    plan = development_plan(*choice)
    records = {k:read_json(results/"runs"/f"{s.job.run_id}.json") for k,s in plan.items()}
    main = records["main"]
    tokens = main["model"]["tokens"]
    engine = main["evaluation"]["identity"]["engine"]
    backend = next((name for name in ("cuda","eigen")
                    if engine==Engine("evaluation",choice[0],None,name).identity),None)
    if not backend:
        raise ValueError("No verified evaluation engine")
    locked = contract(*choice,backend,plan["post-X"].offload,tokens)
    evidence = {}
    for stage,spec in plan.items():
        r = records[stage]
        validate_case(spec,r,backend)
        if r["model"]["tokens"]!=tokens or any(r["model"][k]!=v for k,v in locked["software"].items()):
            raise ValueError("Different token map or software in a development control")
        rid = spec.job.run_id
        evidence[rid] = {"record_sha256":digest(results/"runs"/f"{rid}.json"),
                         "training_seconds":r["training"]["seconds"],"games":r["evaluation"]["executed"],
                         "evaluation_seconds":r["evaluation"]["seconds"],"revision":r["model"]["revision"]}
    return {**locked,"development":evidence,"timing":{str(k):v for k,v in groups.items()}}


def verify():
    """Check the release evidence on training, resume and evaluation, before loading a model."""
    frozen = read_json(LOCK)
    if not frozen.get("at") or not frozen.get("revision"):
        raise ValueError("Missing dated protocol lock")
    require_contract(frozen,measured_contract())
    return frozen


def create():
    """This command is a separate, prospective release. Never infer readiness from the existence of a JSON file."""
    from .encoding import BoardCodec
    from .phases import git_revision

    revision = git_revision()
    state = lock_status()
    if state["locked"] or not state["ready"]:
        raise RuntimeError(f"Cannot create this study lock: {state}")
    for job in jobs():
        if ((LOCAL/job.run_id).exists() or (RESULTS/"runs"/f"{job.run_id}.json").exists()
                or (DATA/"runs"/job.run_id).exists()):
            raise RuntimeError("Registered data already exist. Preserve the prior lock and document amendments.")
    frozen = measured_contract()
    if BoardCodec(frozen["size"]).mapping()!=frozen["tokens"]:
        raise ValueError("Token map differs from the pilot")
    write_json(LOCK,{**frozen,"at":now(),"revision":revision})
    return lock_status()
