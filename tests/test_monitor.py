"""The local monitor serves only public static files and the current journal snapshot."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from go_study.monitor import server


def test_live_and_no_private_exports(tmp_path):
    file = tmp_path/"live.json"
    file.write_text('{"run_id":"scripted"}',encoding="utf-8")
    with server(0,file) as service:
        t = threading.Thread(target=service.serve_forever,daemon=True)
        t.start()
        base = f"http://127.0.0.1:{service.server_port}"
        try:
            assert json.load(urllib.request.urlopen(base+"/live.json"))["run_id"] == "scripted"
            assert b"Qwen" in urllib.request.urlopen(base+"/").read()
            for path in ("/.env","/../.env","/logs/","/live.json.bak","/.git/config"):
                with pytest.raises(urllib.error.HTTPError):
                    urllib.request.urlopen(base+path)
        finally:
            service.shutdown()
