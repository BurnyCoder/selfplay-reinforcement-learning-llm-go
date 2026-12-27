"""Fault-inject a transient or sustained Windows file conflict on the polling endpoint."""
import http.client
import json
import threading
from unittest.mock import Mock

import pytest

from go_study import monitor


@pytest.mark.parametrize("failure",[PermissionError,FileNotFoundError])
def test_atomic_replace_conflict_keeps_live_connection(tmp_path,monkeypatch,failure):
    """Distinguish a journal that hasn't started from one that temporarily cannot be read."""
    path = tmp_path/"live.json"
    with monitor.server(0,path) as service:
        worker = threading.Thread(target=service.serve_forever,daemon=True)
        worker.start()
        client = http.client.HTTPConnection("127.0.0.1",service.server_port,timeout=5)
        try:
            def poll():
                client.request("GET","/live.json")
                response = client.getresponse()
                body = response.read()
                assert int(response.getheader("Content-Length"))==len(body)
                assert response.getheader("Cache-Control")=="no-store"
                return response,body

            response,body = poll()
            assert response.status==200 and json.loads(body)=={}
            connection = client.sock
            path.write_text('{"run_id":"complete"}',encoding="utf-8")
            read = Mock(side_effect=[failure(),monitor.read_json(path)])
            monkeypatch.setattr(monitor,"read_json",read)
            response,body = poll()
            assert response.status==200 and json.loads(body)=={"run_id":"complete"}
            assert read.call_count==2
            # A persistent conflict must not appear as a fresh empty journal.
            read.side_effect = failure()
            response,body = poll()
            assert response.status==503 and response.getheader("Retry-After")=="1"
            assert body==b""
            read.side_effect = None
            read.return_value = {"run_id":"next"}
            response,body = poll()
            assert response.status==200 and json.loads(body)=={"run_id":"next"}
            assert client.sock is connection
        finally:
            client.close()
            service.shutdown()
            worker.join(timeout=3)
