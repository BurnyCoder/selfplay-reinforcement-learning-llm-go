"""The local monitor serves only public static files and the current journal snapshot."""
import http.client
import json
import threading
import urllib.error
import urllib.request

import pytest

from go_study.monitor import server


def test_monitor_reports_real_errors_but_tolerates_disconnected_tabs(tmp_path,capsys):
    """Simulate a closed keep-alive socket and a real handler failure at the server boundary."""
    with server(0,tmp_path/"view.json") as app:
        for failure in (ConnectionResetError(),ConnectionAbortedError(),BrokenPipeError(),ValueError("broken row")):
            try:
                raise failure
            except (ConnectionError,ValueError):
                app.handle_error(None,("127.0.0.1",8875))
            output = capsys.readouterr().err
            if isinstance(failure,ValueError):
                assert "broken row" in output
            else:
                assert not output


def test_explicit_close_delivers_the_full_response_and_reconnects(tmp_path):
    """A short-lived HTTP/1.1 request must not leave the client holding an unusable socket."""
    from go_study.monitor import SITE

    with server(0,tmp_path/"unused.json") as service:
        worker = threading.Thread(target=service.serve_forever,daemon=True)
        worker.start()
        client = http.client.HTTPConnection("127.0.0.1",service.server_port,timeout=5)
        try:
            for path in ("/index.html","/data/study.json"):
                client.request("GET",path,headers={"Connection":"close"})
                with client.getresponse() as response:
                    assert response.status==200
                    assert response.getheader("Connection")=="close" and response.will_close
                    assert response.read()==(SITE/path[1:]).read_bytes()
                assert client.sock is None
        finally:
            client.close()
            service.shutdown()
            worker.join(timeout=3)


def test_video_accepts_single_ranges_for_seeking(tmp_path):
    """The local path supports ordinary, open-ended, suffix and unsatisfiable requests."""
    from go_study.monitor import SITE

    path = "/assets/draw.webm"
    data = (SITE/path[1:]).read_bytes()
    with server(0,tmp_path/"unused.json") as service:
        worker = threading.Thread(target=service.serve_forever,daemon=True)
        worker.start()
        client = http.client.HTTPConnection("127.0.0.1",service.server_port,timeout=5)
        try:
            n = len(data)
            for spec,start,end in [("0-",0,n),("14-33",14,34),("-9",n-9,n),(f"{n-3}-{n+1}",n-3,n)]:
                client.request("GET",path,headers={"Range":"bytes="+spec})
                response = client.getresponse()
                assert response.status==206 and response.getheader("Accept-Ranges")=="bytes"
                assert response.getheader("Content-Range")==f"bytes {start}-{end-1}/{n}"
                assert response.getheader("Content-Type")=="video/webm"
                assert response.read()==data[start:end]
            client.request("GET",path,headers={"Range":f"bytes={n}-"})
            response = client.getresponse()
            assert response.status==416 and response.getheader("Content-Range")==f"bytes */{n}"
            assert not response.read()
        finally:
            client.close()
            service.shutdown()
            worker.join(timeout=3)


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
            # Large responses and a second request should use one loopback connection.
            client = http.client.HTTPConnection("127.0.0.1",service.server_port,timeout=5)
            try:
                client.connect()
                original = client.sock
                for path in ("/data/study.json","/live.json"):
                    client.request("GET",path)
                    response = client.getresponse()
                    assert response.status==200 and response.version==11
                    body = response.read()
                    assert len(body)==int(response.getheader("Content-Length"))
                    assert json.loads(body)
                    assert client.sock is original
            finally:
                client.close()
            for path in ("/.env","/../.env","/logs/","/live.json.bak","/.git/config"):
                with pytest.raises(urllib.error.HTTPError):
                    urllib.request.urlopen(base+path)
        finally:
            service.shutdown()
