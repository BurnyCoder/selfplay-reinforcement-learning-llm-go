"""Cross-check compact CPU search against the production tree on both token interfaces."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_az_training import Words
from test_digit_training import Digits

from go_study.az_model import LanguagePlayer, specification
from go_study.az_trace import collect_rows, journal, turns, verify_turn
from go_study.go import State, replay
from go_study.records import write_lines
from go_study.registry import stable_seed
from go_study.rollout import new_games, record
from go_study.search import choose
from go_study.verbal import DIGIT_RUN, NAME


class Capture:
    def __init__(self,actor):
        self.codec, self.actor = actor.codec,actor
        self.memo,self.log,self.rows = {},self,[]

    def emit(self,event,**payload):
        self.rows.append({"event":event,**payload})

    def predict(self,states):
        _,v,text = self.actor.predict(states)
        for t,val in zip(text,v,strict=True):
            self.memo[t["prompt"]] = dict(t,value=float(val))
        return LanguagePlayer.predictions(self,states,len(states))


@pytest.mark.parametrize("run,actor",[(NAME,Words),(DIGIT_RUN,Digits)])
@pytest.mark.parametrize("train",[True,False])
def test_serial_search_replays_every_answer(run,actor,train,tmp_path):
    """Include ordinary oscillating depths, a live second pass and an exactly duplicated root."""
    player = Capture(actor())
    states = [State(9),replay(9,[0,1,3,7,8,2,4,81]),State(9)]
    seeds = [0,2,3]
    outcomes = choose(states,player.predict,seeds,"alphazero",train=train,trials=16)
    group = [(str(i),s,record(d,s),d.move,seed) for i,(s,d,seed) in
             enumerate(zip(states,outcomes,seeds,strict=True))]
    saved = {"key":["1","0",1],"answers":collect_rows(player.codec,player.rows)}
    result = verify_turn(player.codec,saved,"1",group,train,16)
    assert result["moves"]==3 and result["simulations"]==48
    assert result["queries"]+result["terminal"]==51
    assert result["terminal"] and result["depth_sum"]>result["simulations"]
    write_lines(tmp_path/"events.jsonl.zst",[{"event":"starting"},*player.rows,
                {"event":"move","game":"0","ply":1,"block":1},*player.rows[:1]])
    assert set(journal(tmp_path,player.codec))=={("1","0",1)}
    bad = deepcopy(saved)
    bad["answers"][0]["uses"] += 1
    with pytest.raises(ValueError,match="Unconsumed"):
        verify_turn(player.codec,bad,"1",group,train,16)
    bad = deepcopy(saved)
    bad["answers"][-1]["tokens"].pop()
    with pytest.raises(ValueError):
        verify_turn(player.codec,bad,"1",group,train,16)
    bad = deepcopy(group[0][2])
    bad["q"][int(np.argmax(bad["visits"]))] += .01
    with pytest.raises(ValueError,match="replay differs"):
        verify_turn(player.codec,saved,"1",[(group[0][0],states[0],bad,*group[0][3:]),*group[1:]],train,16)


def test_lone_restored_game_and_uniform_have_distinct_streams():
    """Never infer the mover's seed from its current batch position."""
    spec = specification()
    game = new_games(spec,1,7)[0]
    game.update(moves=[81,81],decisions=[{},{}])
    first,second = turns([game],spec,True)
    assert first[0][-1]==stable_seed(spec.job.seed,"post","self-play",1,7,0)
    assert second[0][-1]==stable_seed(spec.job.seed,"post","self-play",1,7,1)
    pair = [dict(game,opponent="uniform",match_seed=i,color=c,opening=[]) for i,c in enumerate([1,-1])]
    (both,) = turns(pair,spec,False)
    assert [r[-1] for r in both]==[stable_seed(0,"player",0),stable_seed(1,"player",1)]
    for g in pair:
        g["opponent"] = "start"
    assert [[q[0] for q in r] for r in turns(pair,spec,False)]==[["1"],["0","1"],["0"]]


def test_wrong_turn_is_rejected():
    with pytest.raises(ValueError):
        verify_turn(SimpleNamespace(),{"key":["2","other",3]},"1",[("a",State(9))],True,16)
