"""A silent board replay has to preserve passes, both colors and the exact terminal result."""
import json
import subprocess

import pytest

from go_study.draw_scores import RESULT, examples
from go_study.publication import allowed
from go_study.records import read_json


def sample():
    """Use the first qualifying game in the public record, as in the paired board figure."""
    return examples(read_json(RESULT)["blocks"])["both"]


def test_replay_frames_and_equivalent_text():
    from go_study.draw_video import positions, transcript

    ex = sample()
    recorded = list(positions(ex))
    # Every state is after the indicated move. Repeating the board image must retain both passes.
    assert len(recorded)==1+len(ex["moves"])
    for k,(s,passes) in enumerate(recorded):
        assert s.moves==tuple(ex["moves"][:k])
        assert passes==tuple(s.moves[i::2].count(s.pass_move) for i in range(2))
        assert not s.done or k==len(ex["moves"])
        if k and s.moves[-1]==s.pass_move:
            assert s.rows==recorded[k-1][0].rows
    assert recorded[-1][0].done and recorded[-1][0].margin==0
    assert ex["id"] in transcript(ex)
    with pytest.raises(ValueError):
        list(positions(ex|{"passes":[0,0]}))
    with pytest.raises(ValueError):
        list(positions(ex|{"moves":ex["moves"][:-1]}))


def test_video_decodes_and_counts_the_final_hold(tmp_path):
    """Use a separate decoder as a reader would. No model or evaluation worker is needed."""
    from go_study.draw_video import FPS, duration, export, positions

    ex = sample()
    export(ex,tmp_path)
    record = subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams",
                                      "-of","json",str(tmp_path/"draw.webm")])
    stream, = json.loads(record)["streams"]
    assert stream["codec_name"]=="vp9" and stream["avg_frame_rate"]==f"{FPS}/1"
    assert (stream["width"],stream["height"])==(1280,720)
    assert int(stream["nb_read_frames"])==sum(duration(s) for s,_ in positions(ex))
    assert (tmp_path/"draw-cover.png").stat().st_size>0
    assert allowed("docs/assets/draw.webm") and not allowed("docs/unrelated.webm")
