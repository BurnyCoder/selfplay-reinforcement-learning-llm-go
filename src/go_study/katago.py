"""Pinned KataGo analysis processes with disjoint weights, exact history and strict responses.

See https://github.com/lightvector/KataGo/blob/v1.19.0/docs/Analysis_Engine.md .
Never launch a process in a constructor, fetch, report or self-play-only phase.
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tomllib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .go import KOMI, action, coordinate
from .records import atomic, encoded
from .registry import CACHE, PROTOCOL, digest

ASSETS = tomllib.loads((PROTOCOL/"engine.toml").read_text(encoding="utf-8"))
CONFIG = PROTOCOL/"analysis.cfg"
FOLDER = Path(os.getenv("GO_KATAGO", CACHE.parent.parent/"KataGo"))


def asset(name, download=False):
    """Check all third-party bytes, including locally cached archives, before use."""
    entry = ASSETS[name]
    dest = FOLDER / entry["url"].split("/")[-1]
    if not dest.exists() and download:
        with atomic(dest) as tmp, urllib.request.urlopen(entry["url"],timeout=120) as stream:
            with tmp.open("wb") as file:
                shutil.copyfileobj(stream,file)
            if digest(tmp) != entry["sha256"]:
                raise ValueError(f"Bad download {name}")
    if not dest.is_file() or digest(dest) != entry["sha256"]:
        raise ValueError(f"Missing or changed KataGo asset {name}. Run go-study fetch.")
    return dest


def executable(backend):
    """Use only the executable and bundled DLLs from the verified official distribution."""
    archive = asset(backend)
    folder = FOLDER / ASSETS[backend]["sha256"][:16]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name == "katago.exe" or (Path(name).name == name and name.endswith(".dll")):
                content = z.read(name)
                path = folder / name
                if not path.exists() or path.read_bytes() != content:
                    with atomic(path) as tmp:
                        tmp.write_bytes(content)
    return folder/"katago.exe"


def query(s, visits, key):
    """A plain diagram loses superko. Provide every move, even passes, to the engine."""
    if s.done or visits not in (8,64):
        raise ValueError("Invalid engine request")
    return {"id":key, "moves":[["BW"[i%2],coordinate(s.size,m)] for i,m in enumerate(s.moves)],
            "rules":"tromp-taylor","initialPlayer":"B","komi":KOMI[s.size],
            "boardXSize":s.size,"boardYSize":s.size,"maxVisits":visits}


def decode(s, request, reply):
    """Reject warnings, partial answers, symmetry copies and invalid root edge counts."""
    if ("warning" in reply or "error" in reply or reply.get("isDuringSearch") is not False
            or reply.get("id") != request["id"] or reply.get("turnNumber") != len(s.moves)):
        raise ValueError(f"KataGo response failed validation {reply}")
    root = reply.get("rootInfo",{})
    if (root.get("currentPlayer") != ("B" if s.turn==1 else "W")
            or not 0 < root.get("visits",0) <= request["maxVisits"]):
        raise ValueError(f"Unexpected root {root}")
    counts = np.zeros(s.pass_move+1, dtype=np.float64)
    orders, seen = {}, set()
    for row in reply["moveInfos"]:
        move = action(s.size,row["move"])
        edges = row.get("edgeVisits")
        if ("isSymmetryOf" in row or not s.legal[move] or move in seen or row["order"] in orders
                or type(edges) is not int or edges < 0):
            raise ValueError(f"Invalid edge {row}")
        counts[move] = edges
        orders[row["order"]] = move
        seen.add(move)
    total = int(counts.sum())
    if not total or 0 not in orders:
        raise ValueError("No usable edge labels")
    return {"move":orders[0],"target":(counts/total).tolist(), "root_visits":root["visits"],
            "support":total, "query":request, "response":reply}


def runtime_dirs(root):
    """The Windows loader searches each PATH entry, without descending into x86_64.
    https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order
    """
    return sorted({str(dll.parent) for dll in Path(root).rglob("*.dll") if dll.is_file()})


class Engine:
    """Identify replies by query ID since concurrent positions can finish out of order."""

    def __init__(self,role,size,log,backend="cuda"):
        if role not in ("teacher","evaluation") or size not in KOMI or backend not in ("cuda","eigen"):
            raise ValueError("Unknown KataGo role, board or backend")
        net = role if role=="evaluation" else role+str(size)
        if ASSETS[net]["sha256"] == ASSETS["evaluation"]["sha256"] and role=="teacher":
            raise ValueError("Shared teacher/evaluation weights")
        self.role, self.size, self.net = role, size, net
        self.backend, self.log = backend, log
        self.identity = {"role":role, "network":ASSETS[net], "runtime":ASSETS[backend],
                         "config_sha256":digest(CONFIG)}
        self.process, self.counter = None, 0
        self.answers = queue.Queue()

    def start(self):
        """Use CUDA DLLs from the pinned torch environment. Retain stderr in the local journal folder."""
        exe, network = executable(self.backend), asset(self.net)
        bins = runtime_dirs(Path(sys.prefix)/"Lib/site-packages/nvidia")
        env = dict(os.environ,PATH=os.pathsep.join([*bins,os.environ["PATH"]]))
        self.log.emit("loading", stage="KataGo "+self.role, identity=self.identity)
        self.stderr = (self.log.folder/f"{self.log.stamp}-{self.role}.log").open("a",encoding="utf-8")
        self.process = subprocess.Popen([str(exe),"analysis","-config",str(CONFIG),"-model",str(network)],
                                        cwd=self.log.folder,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=self.stderr,text=True,encoding="utf-8",bufsize=1,
                                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))

        def consume(stream):
            # Drain stdout even while large batches are being written to stdin.
            for line in stream:
                self.answers.put(line)
            self.answers.put(None)
        threading.Thread(target=consume,args=(self.process.stdout,),daemon=True).start()

    def batch(self,states,visits,seeds):
        """Match seeds label records. KataGo does not expose a per-request search RNG."""
        if not self.process:
            self.start()
        requests = {}
        for state, seed in zip(states,seeds,strict=True):
            if state.size != self.size:
                raise ValueError("Wrong board for engine")
            self.counter += 1
            key = f"{self.counter}-{seed}"
            q = query(state,visits,key)
            requests[key] = (state,q)
            self.process.stdin.write(encoded(q)+"\n")
        self.process.stdin.flush()
        outputs = {}
        while len(outputs) < len(requests):
            line = self.answers.get(timeout=180)
            if line is None:
                raise RuntimeError("Engine stopped. See the run's KataGo stderr log.")
            reply = json.loads(line)
            key = reply.get("id")
            if key not in requests or key in outputs:
                raise ValueError(f"Unexpected reply {reply}")
            s,q = requests[key]
            self.log.emit("analysis",request=q,reply=reply)
            outputs[key] = decode(s,q,reply)
        return [outputs[key] for key in requests]

    def close(self):
        if self.process:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.stderr.close()
            self.process = None
