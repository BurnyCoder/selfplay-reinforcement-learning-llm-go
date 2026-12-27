"""The local training dashboard stays open while a new language figure is being written."""
import threading
import urllib.error
import urllib.request

import pytest

from go_study import monitor
from go_study.verbal import DIGIT_RUN, NAME


def test_new_figures_visible_without_restart(tmp_path,monkeypatch):
    docs = tmp_path/"docs"
    assets = docs/"assets"
    assets.mkdir(parents=True)
    (docs/"index.html").write_bytes(b"test")
    monkeypatch.setattr(monitor,"SITE",docs)
    with monitor.server(0,tmp_path/"unused.json") as service:
        t = threading.Thread(target=service.serve_forever,daemon=True)
        t.start()
        root = f"http://127.0.0.1:{service.server_port}/assets/"
        try:
            for run in (NAME,DIGIT_RUN):
                for kind in ("first","training","examples","match"):
                    name = f"{kind}-{run}.png"
                    with pytest.raises(urllib.error.HTTPError) as missing:
                        urllib.request.urlopen(root+name,timeout=5)
                    assert missing.value.code==404
                    (assets/name).write_bytes(b"fresh chart")
                    with urllib.request.urlopen(root+name,timeout=5) as response:
                        assert response.read()==b"fresh chart"
            (assets/"unknown.png").write_bytes(b"unlisted")
            with pytest.raises(urllib.error.HTTPError) as unknown:
                urllib.request.urlopen(root+"unknown.png",timeout=5)
            assert unknown.value.code==404
        finally:
            service.shutdown()
            t.join(timeout=3)
