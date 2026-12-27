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


def test_released_frames_match_independent_go_board():
    """Decode the released clip. Compare each intersection, including whose stone carries the marker.
    The second rules implementation is https://mjw.woodcraft.me.uk/sgfmill/doc/1.1.1/boards.html .
    """
    import numpy as np
    from sgfmill.boards import Board

    from go_study.registry import ROOT

    ex = sample()
    raw = subprocess.check_output(["ffmpeg","-v","error","-i",str(ROOT/"docs/assets/draw.webm"),
                                   "-vf","format=rgb24,crop=600:600:35:37,scale=300:300:flags=neighbor",
                                   "-pix_fmt","rgb24","-f","rawvideo","pipe:1"])
    frames = np.frombuffer(raw,np.uint8).reshape(-1,300,300,3)
    game = Board(ex["size"])
    palette = np.array([[237,190,124],[19,32,34],[255,253,243]])
    start = 0
    for k,move in enumerate([None,*ex["moves"]]):
        placed = move is not None and move!=game.side**2
        if placed:
            game.play(*divmod(move,game.side),"b" if k%2 else "w")
        expected = [[{None:0,"b":1,"w":2}[game.get(8-y,x)] for x in range(9)] for y in range(9)]
        count = 8 if not k else 12 if k==len(ex["moves"]) else 1 if placed else 3
        for rgb in frames[start:start+count]:
            # Sample inside each stone but outside the green marker. Compare nearest palette colors
            # because the encoded pixels can differ slightly from the original RGB values.
            points = rgb[35::30,40::30]
            assert np.array_equal(((points[:,:,None,:]-palette)**2).sum(-1).argmin(-1),expected)
            if placed:
                y,col = divmod(move,9)
                marker = rgb[30*(9-y),30*(col+1)].astype(int)
                assert abs(marker-np.array([111,227,190])).max()<20
        start += count
    assert start==len(frames)
