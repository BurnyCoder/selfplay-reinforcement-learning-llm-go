"""Pre-study controls cannot count as study data or silently change the registered schedule."""
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from go_study.calibration import budget
from go_study.evaluation import openings
from go_study.katago import Engine
from go_study.openings import bank
from go_study.records import read_json, write_json
from go_study.registry import DESIGN, RESULTS, jobs
from go_study.study_lock import (
    STAGES,
    contract,
    development_plan,
    experiment_spec,
    lock_status,
    measured_contract,
    published,
    require_contract,
    validate_case,
)

SOURCE = read_json(RESULTS/"runs/dev-timing9-post-A-01.json")
CHOICE = budget({int(k):v for k,v in SOURCE["calibration"]["groups"].items()})


def test_pilot_checks_are_disjoint_and_short_controls_are_not_matched_study_arms():
    plan = development_plan(*CHOICE)
    assert list(plan)==list(STAGES)
    assert [plan[s].job.start for s in STAGES[:2]]==["post","base"]
    assert plan["main"].volume==plan["base-A"].volume==CHOICE[1]
    assert plan["main"].blocks==16 and plan["main"].job.seed!=plan["base-A"].job.seed
    for stage,spec in plan.items():
        assert spec.job.pilot and spec.job.seed not in DESIGN["seeds"] and spec.job.block_one=="pure"
        if stage not in ("main","base-A"):
            assert spec.volume==128 and spec.blocks==1


def test_receipts_cannot_be_substituted_between_jobs_or_publication_stages(tmp_path):
    key = "evaluated-post-A-01"
    path = tmp_path/f"{key}.json"
    assert not published(tmp_path,key)
    stamp = {"verified":True,"github":"rev","pages":"rev","hub":"sha","stage":key}
    write_json(path,stamp)
    assert published(tmp_path,key)
    for k,v in (("stage","trained-post-A-01"),("stage","evaluated-base-A-01"),("hub",None),
                ("verified",False),("pages","earlier")):
        write_json(path,{**stamp,k:v})
        assert not published(tmp_path,key)


def test_no_lock_can_be_written_during_development(tmp_path):
    data = tmp_path/"results"
    write_json(data/"runs/dev-timing9-post-A-01.json",SOURCE)
    status = lock_status(data,tmp_path/"releases",tmp_path/"reviews")
    assert status["choice"]==list(CHOICE)
    assert not status["ready"] and not status["locked"] and status["pending"]
    assert not (data/"lock.json").exists()
    assert not (tmp_path/"releases").exists()
    wrong = deepcopy(SOURCE)
    wrong["training"]["blocks"][0]["seconds"] += 1
    write_json(data/"runs/dev-timing9-post-A-01.json",wrong)
    with pytest.raises(ValueError):
        lock_status(data,tmp_path/"releases",tmp_path/"reviews")


def case(spec):
    """Derive a synthetic completion with the right units, excluding any real match score."""
    record = deepcopy(SOURCE)
    cfg = asdict(spec)
    ident = Engine("evaluation",spec.size,None,"cuda").identity
    record["config"] = cfg
    record["model"].update(settings=cfg,checkpoint=DESIGN[spec.job.start])
    record["training"].update(run_id=spec.job.run_id,examples=spec.volume*spec.blocks,
                              updates=spec.volume*spec.blocks//64,
                              blocks=[{"block":i+1,"source":"pure","examples":spec.volume,"seconds":15}
                                      for i in range(spec.blocks)])
    record["evaluation"] = {"run_id":spec.job.run_id,"executed":192,"scheduled":192,"seconds":100,
                            "identity":{"spec":cfg,"engine":ident,
                                        "openings":[list(x) for x in openings(spec)],
                                        "settings":list(DESIGN["evaluation"]["settings"]),
                                        "weights":{k:record["reload"]["exports"][k] for k in ("start","final")}}}
    return record


def test_published_pilot_requires_the_registered_opponents_in_order():
    """Check the real evaluator schema without starting an engine or changing the archive."""
    spec = development_plan(*CHOICE)["main"]
    pilot = read_json(RESULTS/"runs"/f"{spec.job.run_id}.json")
    # The backend here identifies the archived engine metadata only.
    validate_case(spec,pilot,"cuda")
    identity = pilot["evaluation"]["identity"]
    settings = identity.pop("settings")
    with pytest.raises(ValueError,match="development case"):
        validate_case(spec,pilot,"cuda")
    identity["settings"] = settings[::-1]
    with pytest.raises(ValueError,match="development case"):
        validate_case(spec,pilot,"cuda")


def test_different_match_assignments_or_unfitted_budget_cannot_unlock_training():
    spec = development_plan(*CHOICE)["main"]
    raw = case(spec)
    validate_case(spec,raw,"cuda")
    for group,key,value in [("training","updates",0),("training","examples",0),
                            ("evaluation","executed",191),("reload","matched",False),
                            ("model","dtype","float32")]:
        broken = deepcopy(raw)
        broken[group][key] = value
        with pytest.raises(ValueError):
            validate_case(spec,broken,"cuda")
    for k,v in (("openings",[]),("engine",None),("spec",{}),("weights",{})):
        broken = deepcopy(raw)
        broken["evaluation"]["identity"][k] = v
        with pytest.raises(ValueError):
            validate_case(spec,broken,"cuda")


def test_locked_schedule_includes_both_kinds_of_opening_and_all_seed_bands():
    row = contract(*CHOICE,backend="cuda",offload=False,tokens=SOURCE["model"]["tokens"])
    a,b = bank(row["size"])
    assert row["openings"]["study"]==[list(x) for x in a]
    assert row["openings"]["development"]==[list(x) for x in b[::16]]
    assert row["engine"]["evaluation"]["network"]!=row["engine"]["teacher"]["network"]
    assert row["training"]==DESIGN["training"] and row["seeds"]==DESIGN["seeds"]
    assert len(row["tokens"])==row["size"]**2+1
    require_contract(row,row)
    for field in ("tokens","volume","search","training","openings","backend","source","precision","offload"):
        wrong = deepcopy(row)
        wrong[field] = None
        with pytest.raises(ValueError,match=field):
            require_contract(wrong,row)
    for job in jobs():
        spec = experiment_spec(job,row)
        assert spec.micro==(1 if job.update=="full" else 4)
        assert spec.volume==CHOICE[1] and spec.parallel==16 and spec.trials==16
    with pytest.raises(ValueError):
        experiment_spec(replace(jobs()[0],band=0),row)


def test_build_and_recheck_all_public_dependencies_without_model_calls(tmp_path):
    """This isolated fixture must cover both valid and stale inputs without touching a real lock."""
    data = tmp_path/"results"
    proofs = tmp_path/"verified"
    reviews = tmp_path/"reviews"
    reviews.mkdir()
    timing = SOURCE["training"]["run_id"]
    cases = {s.job.run_id:case(s) for s in development_plan(*CHOICE).values()}
    cases[timing] = SOURCE
    for rid,r in cases.items():
        write_json(data/"runs"/f"{rid}.json",r)
        (reviews/f"{rid}.md").write_text("Fixture",encoding="utf-8")
        for stage in (["trained"] if rid==timing else ["trained","evaluated"]):
            key = f"{stage}-{rid}"
            write_json(proofs/f"{key}.json",{"verified":True,"github":"rev","pages":"rev","hub":"sha","stage":key})
    assert lock_status(data,proofs,reviews)["ready"]
    settings = measured_contract(data)
    assert len(settings["development"])==len(STAGES)
    write_json(data/"lock.json",settings)
    require_contract(read_json(data/"lock.json"),measured_contract(data))
    first = next(iter(cases))
    stale = cases[first]
    stale["training"]["seconds"] += 1
    write_json(data/"runs"/f"{first}.json",stale)
    with pytest.raises(ValueError,match="development"):
        require_contract(settings,measured_contract(data))
    stale["model"]["tokens"][0]["token_id"] += 1
    write_json(data/"runs"/f"{first}.json",stale)
    with pytest.raises(ValueError,match="token map"):
        measured_contract(data)


def test_development_table_separates_collection_from_training_and_inference():
    from go_study.ledger import pilot_table
    from go_study.reports import collect

    data = collect([SOURCE])
    plan = development_plan(*CHOICE)
    text = pilot_table(data,active=plan["main"].job.run_id)
    assert "49,152" in text and "768" in text and "192" in text
    assert "Logged in progress" in text
    assert "dev-search-post-G-02" in text and "dev-search-base-G-03" in text
    assert "Conditional" in text and "64" in text and "Gumbel" in text
    assert "verified" not in text.lower()
    for spec in plan.values():
        assert spec.job.run_id in text
    assert pilot_table(collect([]))==""
