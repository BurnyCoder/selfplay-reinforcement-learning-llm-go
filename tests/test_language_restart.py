"""A restored trajectory can diverge even with identical root text. Check the right denominator."""
from copy import deepcopy

import pytest

from go_study.az_progress import process_totals
from go_study.az_restart import recovery, verify_retained
from go_study.verbal import NAME


def item(index,ply,move):
    """Minimal replay evidence with one visited edge and its return."""
    visits = [0]*82
    visits[move] = 16
    return {"index":index,"ply":ply,"move":move,"visits":visits,"policy":[x/16 for x in visits],
            "q":[0.]*82,"value":0.,"reason_sha256":"b"*64}


def test_changes_use_only_identical_histories_and_keep_first_divergence():
    before = [item(0,49,10),item(1,49,12),item(0,50,14),item(1,50,5)]
    after = deepcopy(before)
    after[0] = item(0,49,13)
    after[2]["reason_sha256"] = "a"*64
    raw = {"run":NAME,"prior":before,"restored":after}
    check = recovery(raw)
    assert check["moves"]==4 and check["matched"]==3 and check["action_changes"]==1
    assert check["text_changes"]==0 and check["visit_changes"]==1
    for reason in ("unsupported","duplicate","shifted"):
        changed = deepcopy(raw)
        if reason=="unsupported":
            changed["prior"][0]["move"] = 16
        if reason=="duplicate":
            changed["restored"].append(changed["restored"][-1])
        if reason=="shifted":
            changed["restored"][0]["ply"] -= 1
        with pytest.raises(ValueError):
            recovery(changed)


def test_compare_every_recovered_move_to_released_games():
    from hashlib import sha256

    from go_study.records import encoded

    d = item(0,1,7)
    d["reason_sha256"] = sha256(encoded([52,1]).encode()).hexdigest()
    game = {"index":0,"moves":[7],"decisions":[dict(deepcopy(d),text={"tokens":[52,1]})]}
    verify_retained([d],[game])
    game["decisions"][0]["q"][7] = .25
    with pytest.raises(ValueError):
        verify_retained([d],[game])


def test_second_interruption_is_distinct_from_the_os_restart():
    from go_study.az_restart import FILE, FOLLOWUP, followup, recovery
    from go_study.records import read_json

    prior,row = read_json(FILE),read_json(FOLLOWUP)
    assert prior["confirmed_at"]==row["checkpoint"]["at"]<row["last_measure"]<row["started"]
    assert row["updates"]==prior["updates"]
    d = recovery(row)
    assert d["matched"]==d["moves"] and d["action_changes"]==0 and d["visit_changes"]>0
    assert "Windows" not in followup(row)
    assert str(d["matched"]) in followup(row)


def test_boot_time_separates_worker_sessions():
    from go_study.az_restart import FILE, detail, note
    from go_study.records import read_json

    raw = read_json(FILE)
    assert raw["last"]<raw["restart"]["boot_utc"]<raw["started"]<raw["resumed"]<raw["confirmed_at"]
    assert "Windows restarted" in note(raw) and "OS restart" in detail(raw)


def test_meter_counts_last_confirmed_observation_prior_to_restart_once():
    def row(minute,seconds,wh):
        return {"at":f"2026-12-27T10:{minute:02d}:00Z","id":NAME,"phase":"training",
                "state":"in progress","resources":{"elapsed_s":seconds,"gpu_wh":wh,"peak_mib":4077}}
    rows = [row(3,120,1),row(4,180,2),row(8,30,.5),row(9,90,1)]
    data = process_totals(rows,NAME,interrupted=(rows[1]["at"],))
    assert data["seconds"]==270 and data["gpu_wh"]==3 and data["intervals"]==2
    assert process_totals(rows[:2],NAME,interrupted=(rows[1]["at"],)) is None
    assert process_totals(rows,NAME,interrupted=(rows[0]["at"],rows[1]["at"])) is None
