"""Read-only loopback view of public docs plus one live, locally produced journal snapshot."""
import mimetypes
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .progress import snapshot
from .records import encoded, read_json
from .registry import LOGS, ROOT

SITE = ROOT/"docs"


def video_range(header,size):
    """Serve one byte interval, counting both ends. Ignore malformed or multipart ranges.
    https://www.rfc-editor.org/rfc/rfc9110.html#section-14.1.2
    """
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})",header,re.IGNORECASE)
    if not match or match.groups()==("",""):
        return None
    first,last = match.groups()
    if not first:
        return max(0,size-int(last)),size
    start = int(first)
    if last and int(last)<start:
        return None
    return start,min(size,int(last)+1) if last else size


def live_row(path):
    """Retry brief access conflicts only. A malformed record must still raise an error.

    The writer uses os.replace. A Windows open can conflict with a concurrent rename.
    https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew
    https://docs.python.org/3.12/library/os.html#os.replace
    """
    for attempt in range(5):
        try:
            if not attempt and not path.exists():
                return {}  # No local journal has been started yet.
            return read_json(path)
        except (PermissionError,FileNotFoundError):
            if attempt==4:
                raise
            time.sleep(0.01 * 2**attempt)


def server(port,live):
    """Serve a fixed list of site assets, with no directory listing, writes, CORS or private navigation.

    Python's http.server is for local monitoring only. Public hosting is static GitHub Pages.
    https://docs.python.org/3/library/http.server.html
    """
    allowed = {"/"+p.relative_to(SITE).as_posix():p for p in SITE.rglob("*")
               if p.is_file() and p.suffix in {".html",".css",".js",".png",".jpg",".json",".gif",".svg",".md",".webm"}
               and p.resolve().is_relative_to(SITE.resolve())}
    # Training can create additional charts after launch. Predeclare exactly their public names.
    from .verbal import DIGIT_RUN, NAME, TERMINAL_RUN

    for run in (NAME,DIGIT_RUN,TERMINAL_RUN):
        for kind in ("first","training","examples","match","shared"):
            name = f"assets/{kind}-{run}.png"
            allowed["/"+name] = SITE/name
    allowed["/"] = allowed["/index.html"]

    class View(BaseHTTPRequestHandler):
        # Keep the connection available for the next snapshot. Every successful response below
        # includes its byte count, as required for persistent connections in Python's server.
        # https://docs.python.org/3.12/library/http.server.html#http.server.BaseHTTPRequestHandler.protocol_version
        protocol_version = "HTTP/1.1"
        timeout = 30

        def do_GET(self):
            host = self.headers.get("Host","").split(":")[0]
            key = urlsplit(self.path).path
            if host not in ("127.0.0.1","localhost"):
                self.send_error(403)
                return
            if key == "/live.json":
                try:
                    row = live_row(live)
                except (PermissionError,FileNotFoundError):
                    # Keep the last complete display until the next successful browser poll.
                    # https://www.rfc-editor.org/rfc/rfc9110.html#section-15.6.4
                    self.send_response(503)
                    self.send_header("Retry-After","1")
                    self.send_header("Cache-Control","no-store")
                    self.send_header("Content-Length","0")
                    if self.close_connection:
                        self.send_header("Connection","close")
                    self.end_headers()
                    return
                # Calculate on request so a monitor upgrade never changes a running trainer.
                if row.get("starting",{}).get("phase")=="training" and row.get("resources"):
                    row["progress"] = snapshot(row)
                body = encoded(row).encode("utf-8")
                content = "application/json"
            elif key in allowed and allowed[key].is_file() and allowed[key].resolve().is_relative_to(SITE.resolve()):
                body = allowed[key].read_bytes()
                content = mimetypes.guess_type(allowed[key].name)[0] or "application/octet-stream"
            else:
                self.send_error(404)
                return
            # Seeking needs a partial response even when the browser initially requests bytes=0-.
            # https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Range_requests
            if key.endswith(".webm"):
                size = len(body)
                span = None if "If-Range" in self.headers else video_range(self.headers.get("Range",""),size)
                if span is None:
                    self.send_response(200)
                elif span[0]>=size:
                    self.send_response(416)
                    self.send_header("Content-Range",f"bytes */{size}")
                    body = b""
                else:
                    start,end = span
                    self.send_response(206)
                    self.send_header("Content-Range",f"bytes {start}-{end-1}/{size}")
                    body = body[start:end]
                self.send_header("Accept-Ranges","bytes")
            else:
                self.send_response(200)
            self.send_header("Content-Type",content)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(body)))
            if self.close_connection:
                self.send_header("Connection","close")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self,*args):
            """Avoid printing the same path for each dashboard poll."""

    class LocalServer(ThreadingHTTPServer):
        # Allow several browsers to fetch simultaneous CSS, JSON and SVG assets on Windows.
        request_queue_size = 32

        def shutdown_request(self,request):
            """Give length-delimited clients a bounded opportunity to close before sending FIN.

            https://www.rfc-editor.org/rfc/rfc9112.html#section-9.6
            https://github.com/python/cpython/blob/3.12/Lib/socketserver.py#L470-L483
            """
            # A post-FIN wait alone lost data on this Windows loopback connection. A client
            # that expects EOF instead of reading Content-Length waits at most one second.
            try:
                request.settimeout(1)
                request.recv(1)
            except OSError:
                # The peer may have disconnected, or the timeout may have expired.
                pass
            finally:
                super().shutdown_request(request)

        def handle_error(self,request,client_address):
            """Closing a tab can reset its idle keep-alive socket. Keep all other diagnostics.

            https://docs.python.org/3.12/library/socketserver.html#socketserver.BaseServer.handle_error
            """
            if not isinstance(sys.exception(),(ConnectionResetError,ConnectionAbortedError,BrokenPipeError)):
                super().handle_error(request,client_address)

    return LocalServer(("127.0.0.1",port),View)


def serve():
    """The monitor never starts, stops or changes a training run."""
    with server(int(os.environ.get("GO_LOCAL_PORT","8875")),LOGS/"live.json") as service:
        print(f"Go monitor at http://127.0.0.1:{service.server_port}/",flush=True)
        service.serve_forever()
