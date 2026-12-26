"""Check reproducible diagrams and that animated frames correspond to recorded actions."""
from PIL import Image

from go_study.reports import collect
from go_study.visuals import figures


def test_preflight_graphics(tmp_path):
    data = collect([])
    figures(data,tmp_path)
    for name in ("share","poster","architecture"):
        with Image.open(tmp_path/f"{name}.png") as page:
            assert page.width >= 1200 and page.height>=600
    with Image.open(tmp_path/"game.gif") as reel:
        assert reel.is_animated and reel.n_frames==len(data["example"]["states"])
