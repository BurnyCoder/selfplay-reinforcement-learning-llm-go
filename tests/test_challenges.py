"""Preserve original checkpoint comparisons while testing the new independent opening banks."""
from dataclasses import replace

import pytest

from go_study.challenges import CASES, EXTRA, Challenge, choose_repeat, next_case
from go_study.go import replay
from go_study.head_to_head import batches, summarize
from go_study.openings import bank, family
from go_study.records import read_lines
from go_study.scripted import Quiet, Scripted
from go_study.study_lock import development_spec
from go_study.training import Workspace


def test_opening_families_streams_and_historical_design_are_preserved():
    """Match the treatment, color and opening keys across players, then change only the bank for replication."""
    fixed = batches(9)
    locked,dev = bank(9)
    known = {family(replay(9,h)) for h in locked+dev[::16]}
    known |= {family(replay(9,r["opening"])) for r in fixed[0][1]}
    plan = CASES[0].plan(9)
    assert plan==CASES[1].plan(9)==CASES[2].plan(9)
    for offset,p in [(5,plan),(9,replace(CASES[0],repeat=True).plan(9))]:
        histories = [tuple(g["opening"]) for g in p[0][1]]
        assert histories==[dev[i+j] for i in range(0,64,16) for j in range(offset,offset+4)]
        observed = {family(replay(9,h)) for h in histories}
        assert len(observed)==16 and known.isdisjoint(observed)
        known |= observed
        assert p[0][1]==p[2][1] and p[1][1]==p[3][1]
        assert [x["color"] for _,group in p for x in group]==([1]*16+[-1]*16)*2
        assert len({x["match_seed"] for _,group in p for x in group})==32


def score(case,wins,draws=0):
    """Supply an illustrative score where points and outright wins can differ."""
    return {"id":case.name,"scores":{"puct":{"games":32,"wins":wins,"draws":draws,
             "losses":32-wins-draws,"points":wins+draws/2},"direct":{"games":32,"wins":32}}}


def test_repeat_is_reserved_for_first_searched_majority():
    base,early,late = CASES[:3]
    assert [c.key for c in CASES[:3]]==["base","post-first","post-final"]
    assert next_case([])==base
    assert next_case([score(base,23)])==early
    assert choose_repeat([score(base,16,12)]) is None
    failed = [score(base,13,6),score(early,16,1),score(late,4,0)]
    assert choose_repeat(failed) is None
    assert next_case(failed)==EXTRA[0]
    won = [failed[0],score(early,17),score(late,32)]
    repeat = replace(early,repeat=True)
    assert choose_repeat(won)==repeat==next_case(won)
    assert next_case([*won,score(repeat,0)]) is None
    from go_study.challenge_report import verdict

    assert "No searched majority" in verdict(failed)
    assert "pending" in verdict(won)
    assert "did not repeat" in verdict([*won,score(repeat,16,16)])
    assert "repeated" in verdict([*won,score(repeat,17)])
    for tampered in ([won[-1]],[*won,score(replace(late,repeat=True),24)]):
        with pytest.raises(ValueError):
            next_case(tampered)
    with pytest.raises(ValueError):
        Challenge("other","main","fixed")


def test_saved_original_does_not_count_as_a_new_win(tmp_path):
    """Build a temporary publication from test scores, never touching the study directory."""
    from go_study.publication import challenge_files
    from go_study.records import read_json
    from go_study.registry import LOCAL, RESULTS, digest
    from go_study.reports import study_text

    data = read_json(RESULTS/"study.json")
    original = data["duel"]
    first = CASES[0]
    fake = dict(original,id=first.name,key=first.key,archive=first.archive,repeat=False,
                label=first.label,updates=48)
    data["challenges"] = [fake]
    text = study_text(data)
    assert "Latest head-to-head" in text and "No searched majority" in text and "Base, first block" in text
    assert "lost all 32 games" in text
    assert challenge_files([fake],"another-source",tmp_path)=={}
    folder = tmp_path/fake["source"]
    folder.mkdir()
    target = folder/fake["archive"]
    target.write_bytes(b"fixture")
    fake["sha256"] = digest(target)
    assert challenge_files([fake],fake["source"],tmp_path)=={f"runs/{fake['source']}/{target.name}":target}
    fake["archive"] = "../"+first.archive
    with pytest.raises(ValueError):
        challenge_files([fake],fake["source"],tmp_path)
    fake["archive"] = first.archive
    target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        challenge_files([fake],fake["source"],tmp_path)
    assert not str(tmp_path).startswith(str(LOCAL))


def test_scheduled_checkpoints_and_budgets_are_bound_to_source(tmp_path):
    """Reuse the actual checkpoint evaluator on a scripted 7x7 environment with lightweight rollouts."""
    from go_study.head_to_head import audit, play_matches

    for case in CASES+EXTRA:
        spec = replace(development_spec(case.stage,7,64),trials=2)
        spec = replace(spec,job=replace(spec.job,run_id=case.name))
        space = Workspace(tmp_path/case.key,tmp_path/case.key/"work")
        hashes = {"start":"a"*64,case.checkpoint:"b"*64}
        args = {"plan":case.plan(7),"checkpoint":case.checkpoint}
        play_matches(spec,space,Quiet(),Scripted(),Scripted(),hashes,archive=case.archive,**args)
        games = list(read_lines(space.raw/case.archive))
        assert {g["checkpoint"] for g in games}=={case.checkpoint}
        assert {g["run_id"] for g in games}=={case.name}
        rows = audit(spec,games,**args)
        assert summarize(rows,[])["puct"]["games"]==32
        from go_study.duel_report import compact, write

        evidence = {"id":case.name,"source":"dev-source","games":rows,"weights":hashes,"size":7,
                    "trials":2,"scores":summarize(rows,[]),"sensitivity":summarize(rows,[]),
                    "overlap":{"families":[],"remaining":16},"resources":{"elapsed_s":12}}
        checked = compact(evidence,spec,hashes,plan=case.plan(7),source="dev-source")
        full = dict(checked,key=case.key,repeat=False,updates=1,archive=case.archive,
                    checkpoint=case.checkpoint,label=case.label)
        write(full,tmp_path/case.key)
        release = (tmp_path/case.key/"experiment.md").read_text(encoding="utf-8")
        assert case.name+".png" in release and case.archive in release and case.label in release
        assert "post-trained pilot exports" not in release and "head-to-head.json" not in release
        with pytest.raises(ValueError):
            audit(spec,games,plan=batches(7),checkpoint=case.checkpoint)
        with pytest.raises(ValueError):
            audit(spec,games,**dict(args,checkpoint="start"))
        with pytest.raises(ValueError):
            play_matches(spec,space,Quiet(),None,None,hashes,archive=case.archive,
                         plan=replace(case,repeat=True).plan(7),checkpoint=case.checkpoint)


def test_search_training_follows_three_failures_and_stops_at_first_win():
    """Only a failure of all scheduled players can advance to an altered search."""

    initial = [score(c,16,1) for c in CASES]
    post,base = EXTRA
    assert next_case(initial)==post
    assert next_case([*initial,score(post,16)])==base
    assert next_case([*initial,score(post,16),score(base,15)]) is None
    won = [*initial,score(post,18)]
    repeat = replace(post,repeat=True)
    assert choose_repeat(won)==repeat==next_case(won)
    assert next_case([*won,score(repeat,5)]) is None
    with pytest.raises(ValueError):
        next_case([*won,score(base,22)])
    with pytest.raises(ValueError):
        next_case([*initial,score(base,22)])
    with pytest.raises(ValueError):
        next_case([*initial,score(post,14),score(base,20),score(repeat,21)])


def test_matched_search_arms_use_same_actor_initialization_and_only_one_block():
    """The search intervention must not change Qwen, the heads, the seed, or inference."""
    from dataclasses import asdict

    from go_study.challenges import check_start

    for controlled,reference in zip(EXTRA,[CASES[1],CASES[0]],strict=True):
        a = development_spec(reference.stage,9,3072)
        g = development_spec(controlled.stage,9,3072)
        assert reference.plan(9)==controlled.plan(9)
        assert g.job.search=="gumbel" and a.job.search=="puct"
        assert g.job.arm=="G" and g.blocks==1 and g.trials==16
        assert replace(g,job=a.job)==replace(a,blocks=1)
        assert replace(g.job,run_id=a.job.run_id,arm="A",search="puct")==a.job
        source = {"config":asdict(a),"reload":{"exports":{"start":"a"*64},"matched":True}}
        check_start(g,source,"a"*64)
        with pytest.raises(ValueError):
            check_start(g,source,"b"*64)
        source["config"]["job"]["seed"]+=1
        with pytest.raises(ValueError):
            check_start(g,source,"a"*64)


def test_extra_training_is_conditional_and_replayable(monkeypatch):
    """Neither an outstanding original game nor a majority may be bypassed."""
    from go_study import challenges

    results = []
    monkeypatch.setattr(challenges,"completed",lambda:results)
    post,base = (development_spec(c.stage,9,3072) for c in EXTRA)
    with pytest.raises(ValueError):
        challenges.require_search_turn(post)
    results.extend(score(c,14) for c in CASES)
    challenges.require_search_turn(post)
    with pytest.raises(ValueError):
        challenges.require_search_turn(base)
    results.append(score(EXTRA[0],14))
    challenges.require_search_turn(base)
    results[0] = score(CASES[0],17)
    with pytest.raises(ValueError):
        challenges.require_search_turn(base)
