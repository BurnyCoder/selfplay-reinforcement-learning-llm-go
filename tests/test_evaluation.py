"""Ground paired games, stage order and recovery in a mock player that cannot learn."""
from dataclasses import replace

import numpy as np
import pytest

from go_study.calibration import development
from go_study.evaluation import Evaluator, Opponents, matches, overlap, stages
from go_study.go import State, replay, transform
from go_study.openings import bank
from go_study.records import read_lines
from go_study.registry import jobs
from go_study.scripted import Quiet, Scripted
from go_study.training import Spec, Workspace


def test_evaluate_search_first_and_keep_exact_pairings():
    first = jobs()[0]
    spec = Spec(first, 9, 64)
    assert stages(first) == [("puct","start"),("puct","final"),("direct","start"),
                             ("direct","final"),("direct","first")]
    games = matches(spec, "start")
    assert len(games) == 768 and len(matches(spec, "first")) == 256
    assert games == matches(replace(spec, job=jobs()[1]), "final")
    assert set(tuple(g["opening"]) for g in games) == set(bank(9)[0])
    assert len({g["match_seed"] for g in games}) == 768
    assert sum(len(matches(spec, c)) for _, c in stages(first)) == first.games
    assert all(len(stages(job)) == 4 + bool(job.interim_games) for job in jobs())


class Fake:
    """Always play pass, including against a pass. No external program needed."""
    def play(self, name, states, seeds):
        return [(s.pass_move, {"bot":name}) for s in states]


def test_fixed_bot_ordering():
    states = [State(7), replay(7, [1,0])]
    with Opponents() as bots:
        for bot in ("tactical","uct"):
            first = bots.play(bot, states, [11,33])
            second = bots.play(bot, states[::-1], [33,11])
            assert first == second[::-1]


def test_resume_evaluation_and_detect_corrupt_match(tmp_path):
    job = development("post","A",1,"verify")
    player = Scripted()
    spec = Spec(job, 7, 64, parallel=8, trials=2)
    a, b = [Workspace(tmp_path/x, tmp_path/x/"local") for x in ("a","b")]
    for space in (a,b):
        for name in ("start","final"):
            player.export(space.weights(name))
    def stop(event):
        if event == "batch":
            raise InterruptedError
    with pytest.raises(InterruptedError):
        Evaluator(spec,player,Fake(),Quiet(),a).run(stop)
    run = Evaluator(spec,player,Fake(),Quiet(),a)
    actual = run.run()
    expected = Evaluator(spec,player,Fake(),Quiet(),b).run()
    assert expected["scores"] == actual["scores"]
    assert actual["scheduled"] == actual["executed"] == 4*6*4*2
    games_a = list(read_lines(a.raw/"matches.jsonl.zst"))
    assert games_a == list(read_lines(b.raw/"matches.jsonl.zst"))
    assert games_a[0]["mode"] == "puct"
    assert all(tuple(x["opening"]) in bank(7)[1] for x in games_a)
    assert not set(map(tuple, bank(7)[0])) & {tuple(x["opening"]) for x in games_a}
    for g in games_a:
        assert replay(7,g["moves"]).winner == g["winner"]
        assert 2*g["points"]-1 == g["color"]*g["winner"]
    a.weights("start").write_bytes(b"modified")
    with pytest.raises(ValueError):
        run.run()


def test_overlap_aliases_and_denominator():
    a, b = bank(7)[0][:2]
    game = {"size":7, "moves":[transform(7,1)[x] for x in a]+[49,49]}
    checked = overlap([game], [a,b])
    assert checked["families"] == [0] and checked["exact"] == []
    assert checked["histories"] == [0] and checked["remaining"] == 1
    assert checked["max_depth"] == len(a)
    assert np.isfinite(checked["remaining"])
