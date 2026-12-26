"""Data-only protocol and environment access. Never import torch on the planning path."""
import csv
import hashlib
import json
import os
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
PROTOCOL = ROOT / "protocol"
DESIGN = tomllib.loads((PROTOCOL / "study.toml").read_text(encoding="utf-8"))
DATA = Path(os.environ.get("GO_DATA", ROOT / "private"))
CACHE = Path(os.environ.get("GO_HUB_CACHE", DATA / "hub"))
LOGS = Path(os.environ.get("GO_LOG_DIR", ROOT / "logs")).resolve()
RESULTS = ROOT / "results"
LOCAL = RESULTS / "local"


def digest(path):
    """Stream large files without loading weights into RAM. Normalize only protocol text elsewhere."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_seed(*parts):
    """Derive independent, order-invariant RNG streams without process-randomized hash()."""
    data = json.dumps(parts, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little") & ((1 << 63) - 1)


@dataclass(frozen=True)
class Job:
    """One CSV assignment. A pilot is created separately and can never enter jobs()."""
    number: int
    run_id: str
    band: int
    seed_index: int
    seed: int
    start: str
    arm: str
    block_one: str
    parent_games: str
    output: str
    update: str
    search: str
    endpoint_games: int
    interim_games: int

    @property
    def games(self):
        return self.endpoint_games + self.interim_games

    @property
    def pilot(self):
        return self.band == 0


def jobs():
    """Read the publicly frozen CSV. Reject accidental amendments or line-ending drift."""
    result = []
    with (PROTOCOL / "jobs.csv").open("r", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            result.append(Job(**{name: field.type(record[name]) for name, field
                                 in Job.__dataclass_fields__.items()}))
    check_jobs(result)
    return result


def check_jobs(rows):
    """Check all columns against registration v1, not just the overall count."""
    digests = {
        "study.toml": "4ba9313cf544208977d1043c972893c508e0b0f5177a6cb59890678769802761",
        "jobs.csv": "45f0b3de358ca3d5ffad047546b39ec47347b01d58d4db1497917a89ad1759af",
    }
    for name, expected in digests.items():
        data = (PROTOCOL / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} differs from preregistration v1")
    with (PROTOCOL / "jobs.csv").open(encoding="utf-8") as file:
        expected = list(csv.DictReader(file))
    if len(rows) != 180 or len(expected) != len(rows):
        raise ValueError("Missing or duplicate assignments")
    for job, ref in zip(rows, expected, strict=True):
        if {k: str(v) for k, v in asdict(job).items()} != ref:
            raise ValueError(f"Unregistered or reordered assignment {job.run_id}")


def next_job(completed):
    """Permit only the next unreviewed job. A finished release must include its audit."""
    rows = jobs()
    if set(completed) != {r.run_id for r in rows[:len(completed)]}:
        raise ValueError("Study receipts are out of sequence")
    return rows[len(completed)] if len(completed) < len(rows) else None


def overview():
    """Return prospective counts without reading research outcomes."""
    rows = jobs()
    return {"first_pair": [r.run_id for r in rows[:2]], "jobs": len(rows),
            "configurations": len({(r.start, r.arm) for r in rows}),
            "evaluation_games": sum(r.games for r in rows),
            "bands": [sum(r.band == b for r in rows) for b in (1, 2, 3)]}
