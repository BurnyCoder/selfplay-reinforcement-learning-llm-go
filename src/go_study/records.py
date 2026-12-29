"""Crash-safe study records and local-only full inference logs.

Atomic replacement follows https://docs.python.org/3/library/os.html#os.replace .
Tensors stay in local recovery files. Releases use JSON and safetensors only.
"""
import json
import os
import shutil
import sys
import time
import zipfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import psutil
import zstandard as zstd

from .registry import DATA, LOGS, digest


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def encoded(data):
    """Reject silent NaNs in scores and masks before writing a damaged record."""
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextmanager
def atomic(path):
    """Publish a complete file in the same directory. Briefly retry locked Windows readers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        yield tmp
        with tmp.open("r+b") as f:
            os.fsync(f.fileno())
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.01 * 2**attempt)
    except BaseException as error:
        # Cleanup is secondary. A locked temporary file must never obscure the failed write.
        # https://docs.python.org/3/library/exceptions.html#BaseException.add_note
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup:
            error.add_note(f"Could not remove temporary file: {cleanup}")
        raise


def write_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(encoded(obj)+"\n", encoding="utf-8", newline="\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_lines(path, rows):
    """Stream full games in zstd frames. No partial final block becomes visible."""
    with atomic(path) as tmp, zstd.open(tmp, "wt", encoding="utf-8") as file:
        for record in rows:
            file.write(encoded(record)+"\n")


def read_lines(path):
    with zstd.open(path, "rt", encoding="utf-8") as file:
        for row in file:
            yield json.loads(row)


class Meter:
    """Sample host usage and device power. Treat unmeasurable fields as missing, not zero."""

    def __init__(self):
        self.start = self.last = time.monotonic()
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.peaks = {}
        self.wh = 0.
        self.nvml = None
        # Also honor the CPU-only setting for NVML, which bypasses the CUDA runtime.
        # https://docs.pytorch.org/docs/stable/cuda_environment_variables.html
        if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.nvml = pynvml
        except (ImportError, OSError, RuntimeError):
            pass
        except Exception as exc:
            # NVML may be absent on a CPU-only reviewer host.
            if type(exc).__module__ != "pynvml":
                raise

    def sample(self):
        """Integrate sampled whole-GPU power. Host energy and idle attribution are unknown."""
        t = time.monotonic()
        mem = psutil.virtual_memory()
        usage = {"elapsed_s": round(t-self.start, 3), "cpu_percent": psutil.cpu_percent(),
                 "process_cpu_percent": self.process.cpu_percent(),
                 "ram_gib": round(mem.used / 2**30, 3), "ram_percent": mem.percent,
                 "rss_gib": round(self.process.memory_info().rss / 2**30, 3)}
        for area, path in (("logs", LOGS), ("data", DATA)):
            if path.exists():
                usage[f"{area}_free_gib"] = round(shutil.disk_usage(path).free / 2**30, 2)
        if self.nvml is not None:
            nv, gpu = self.nvml, self.handle
            try:
                usage["gpu_percent"] = nv.nvmlDeviceGetUtilizationRates(gpu).gpu
                usage["vram_mib"] = round(nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**20, 1)
                usage["gpu_w"] = nv.nvmlDeviceGetPowerUsage(gpu) / 1000
                self.wh += usage["gpu_w"] * (t-self.last) / 3600.
                usage["gpu_wh"] = round(self.wh, 4)
                rate = os.getenv("GO_ELECTRICITY_PER_KWH")
                if rate:
                    usage["gpu_energy_cost"] = self.wh * float(rate) / 1000.
                    usage["currency"] = os.getenv("GO_CURRENCY", "USD")
            except nv.NVMLError:
                pass
        self.last = t
        for key in ("rss_gib", "ram_gib", "gpu_percent", "vram_mib", "cpu_percent", "gpu_w"):
            if key in usage:
                self.peaks[key] = max(usage[key], self.peaks.get(key, 0))
        return {**usage, "peaks": dict(self.peaks)}


class Paused(Exception):
    """Stop only after the current move or optimizer step can be recovered."""


def request_pause(run,root=LOGS):
    """Address a specific running session so a delayed request cannot pause a future run."""
    live = read_json(root/"live.json")
    start = live["starting"]
    phase = start["phase"]
    rid = run+("-evaluation" if phase=="evaluation" else "")
    if (live["run_id"]!=rid or start["settings"]["job"]["run_id"]!=run or
            any(k in live for k in ("paused","complete","verified","error"))):
        raise ValueError("This worker is not active or has already completed its updates")
    write_json(root/rid/"pause.json",{"at":start["at"]})
    return f"Requested a pause of {run} after a recoverable {phase} step. Check live.json for paused."


def sync_journal(log):
    """Make the prediction and update records readable before committing a newer cursor."""
    if isinstance(log, Journal) and log.handle is not None:
        # A block alone can leave a partial frame after a hard stop. End it, then sync the file.
        # https://python-zstandard.readthedocs.io/en/latest/compressor.html#zstandard.ZstdCompressionWriter.flush
        # https://docs.python.org/3.12/library/os.html#os.fsync
        log.handle.flush(zstd.FLUSH_FRAME)
        os.fsync(log.handle.fileno())


def pause_requested(log):
    """One local file lookup at a safe boundary. Scripted and test journals need no signal."""
    if not isinstance(log,Journal) or "starting" not in log.live:
        return False
    path = log.folder/"pause.json"
    return path.is_file() and read_json(path)["at"]==log.live["starting"]["at"]


class Journal:
    """Print every full event immediately and maintain a small bounded dashboard snapshot."""

    def __init__(self, run, root=LOGS, rotate=128*1024**2):
        self.run = run
        self.root, self.folder = Path(root), Path(root)/run
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stamp = now().replace(":", "-") + f"-{time.time_ns()}"
        self.segment, self.length = 0, 0
        self.rotate, self.handle = rotate, None
        self.live = {"run_id": run, "events": [], "curve": [], "blocks": []}
        self.meter = Meter()
        self.refresh = 0.
        self.events = 0

    def __enter__(self):
        return self

    def emit(self, event, **payload):
        """Never abbreviate model input or output. The browser receives a separate preview."""
        self.events += 1
        entry = {"at": now(), "event": event, "run_id": self.run, "sequence": self.events, **payload}
        text = encoded(entry)+"\n"
        if self.handle is None or self.length >= self.rotate:
            if self.handle:
                self.handle.close()
            self.segment += 1
            self.length = 0
            path = self.folder / f"{self.stamp}-{self.segment:05d}.jsonl.zst"
            self.handle = zstd.ZstdCompressor(level=1).stream_writer(path.open("wb"))
        data = text.encode("utf-8")
        self.handle.write(data)
        self.handle.flush(zstd.FLUSH_BLOCK)
        self.length += len(data)
        if sys.stdout is not None:
            sys.stdout.write(text)
            sys.stdout.flush()
        self.live["at"] = entry["at"]
        self.live[event] = entry
        if event == "block":
            self.live["blocks"].append(entry)
        if event == "update":
            self.live["curve"] = (self.live["curve"] + [entry])[-500:]
        if event not in {"prediction", "train_batch", "move", "analysis", "reason_prompts", "explaining"}:
            self.live["events"] = (self.live["events"]+[entry])[-16:]
        if time.monotonic() >= self.refresh or event in {"complete","error","loading","checkpoint"}:
            self.live["resources"] = self.meter.sample()
            write_json(self.root/"live.json", self.live)
            self.refresh = time.monotonic() + 1.

    def __exit__(self, kind, value, tb):
        if kind is Paused:
            self.emit("paused",stage=str(value))
            (self.folder/"pause.json").unlink(missing_ok=True)
        elif kind is not None:
            self.emit("error", message=f"{kind.__name__}: {value}")
        if self.handle:
            self.handle.close()
        write_json(self.root/"live.json", self.live)
        return kind is Paused


class Snapshots:
    """Two recovery slots plus a committed manifest. Never unpickle downloaded checkpoints.

    Follow https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html .
    Recovery stores tensors and plain containers only and uses weights_only=True.
    """

    def __init__(self, folder, identity):
        self.folder = Path(folder)
        self.pointer = self.folder/"latest.json"
        self.identity = identity
        self.valid = None

    def current(self):
        return self.folder/read_json(self.pointer)["slots"][0]["file"]

    def _entries(self):
        if not self.pointer.exists():
            return []
        meta = read_json(self.pointer)
        if meta["identity"] != self.identity:
            raise ValueError("Recovery belongs to a different configuration")
        return meta["slots"]

    def save(self, payload):
        """Write the new slot first. A crash before pointer replacement preserves the previous slot."""
        import torch

        entries = self._entries()
        previous = self.valid or (entries[0] if entries else None)
        name = "b.pt" if previous and previous["file"] == "a.pt" else "a.pt"
        path = self.folder/name
        with atomic(path) as tmp:
            # Own the handle so a failed serializer releases it before atomic() tries cleanup.
            # https://docs.pytorch.org/docs/stable/generated/torch.save.html
            with tmp.open("wb") as stream:
                torch.save(payload, stream)
            # Check every record without loading a second optimizer into RAM.
            # https://docs.python.org/3/library/zipfile.html#zipfile.ZipFile.testzip
            try:
                with zipfile.ZipFile(tmp) as archive:
                    if not archive.namelist() or archive.testzip() is not None:
                        raise OSError("Damaged checkpoint archive")
            except zipfile.BadZipFile as cause:
                raise OSError("Invalid checkpoint archive") from cause
        item = {"file": name, "sha256": digest(path), "at": now()}
        slots = [item, previous] if previous else [item]
        write_json(self.pointer, {"identity": self.identity, "slots": slots})
        self.valid = item

    def restore(self):
        """Fall back only to a fully verified slot from the same run."""
        import torch

        entries = self._entries()
        for item in entries:
            path = self.folder/item["file"]
            if path.exists() and digest(path) == item["sha256"]:
                self.valid = item
                return torch.load(path, map_location="cpu", weights_only=True)
        if entries:
            raise RuntimeError("No intact recovery slot")
        return None
