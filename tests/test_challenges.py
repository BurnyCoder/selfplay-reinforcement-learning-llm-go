"""Preserve original checkpoint comparisons while testing the new independent opening banks."""
from dataclasses import replace

import pytest

from go_study.challenges import CASES, Challenge, choose_repeat, next_case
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
    assert next_case(failed) is None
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

    for case in CASES[:3]:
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
