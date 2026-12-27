"""Interrupt the real loops between groups without asking for a pause or a manual save."""
from dataclasses import replace

import pytest
import zstandard as zstd
from test_az_training import Words

from go_study import records
from go_study.az_match import batches
from go_study.az_model import specification
from go_study.evaluation import Evaluator, Opponents
from go_study.head_to_head import InitialPlayer
from go_study.records import Journal, read_lines
from go_study.scripted import Quiet
from go_study.training import Runner, Workspace


@pytest.mark.parametrize("event", ["move", "update"])
def test_restart_after_whole_language_group(tmp_path,event):
    """Stop immediately after a search or update. The old timer would save neither."""
    spec = replace(specification(),volume=64,parallel=8)
    space = Workspace(tmp_path/"data",tmp_path/"work")
    runner = Runner(spec,Words(),Quiet(),space)

    def cut(stage):
        if stage==event:
            raise InterruptedError

    runner.hook = cut
    with pytest.raises(InterruptedError):
        runner.run()
    resumed = Runner(spec,Words(),Quiet(),space)
    resumed.start()
    cursor = resumed.cursor
    if event=="move":
        assert cursor["active"] and cursor["active"]==runner.cursor["active"]
        assert {len(g["decisions"]) for g in cursor["active"]}=={1}
    else:
        assert cursor["offset"]==cursor["examples"]==64
        assert cursor["updates"]==resumed.player.counter==1
        assert cursor["metrics"]==runner.cursor["metrics"]


@pytest.mark.parametrize("label,side",[("primary",1),("primary",0),("uniform",0)])
def test_resume_between_evaluation_actors(tmp_path,label,side):
    """Preserve both the initial opponent turn and a mixed-color uniform batch."""
    spec = specification()
    group = batches(label,spec.job.run_id)[side]
    roles = []

    class Blocked(Words):
        def predict(self,states):
            roles.append([s.turn for s in states])
            raise InterruptedError

    def evaluator(root,interrupt=False):
        first = group[0]["color"]==1 and label=="primary"
        opponent = InitialPlayer(Blocked() if interrupt and first else Words(),spec.trials)
        opponent.mode = "alphazero"
        if label=="uniform":
            opponent = Opponents()
        player = Blocked() if interrupt and not first else Words()
        return Evaluator(spec,player,opponent,Quiet(),Workspace(tmp_path/"data",tmp_path/root))

    def play(e):
        return e.batch(group,"alphazero","final",lambda _:None)

    stopped = evaluator("restart",True)
    with pytest.raises(InterruptedError):
        play(stopped)
    assert roles and stopped.active.exists()
    saved = list(read_lines(stopped.active))
    for g in saved:
        assert len(g["decisions"])==int(label=="primary" or g["color"]==-1)
    assert play(evaluator("restart"))==play(evaluator("fresh"))
    assert not stopped.active.exists()


def test_committed_predictions_survive_unfinished_zstd_frame(tmp_path,capsys):
    """Read the actual bytes visible before closing the writer, then append another frame."""
    with Journal("fixture",root=tmp_path) as log:
        log.emit("move",ply=1)
        records.sync_journal(log)
        path, = log.folder.glob("*.jsonl.zst")
        frame = zstd.ZstdDecompressor().decompressobj()
        assert b'"ply":1' in frame.decompress(path.read_bytes())
        assert frame.eof
        log.emit("move",ply=2)
        records.sync_journal(log)
        assert [e["ply"] for e in read_lines(path)]==[1,2]
    assert [e["ply"] for e in read_lines(path)]==[1,2]
