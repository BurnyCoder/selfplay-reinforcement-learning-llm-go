"""Build the prospective schedule using only Python 3.11+ and the registered design.

The register is independent of model, hardware and result files. It cannot change
the study in response to observed scores. See reports/preregistration.md.
"""
import csv
import io
import tomllib
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_design():
    """Load immutable settings using https://docs.python.org/3/library/tomllib.html."""
    with (HERE / "study.toml").open("rb") as stream:
        return tomllib.load(stream)


def schedule(design):
    """Emit the exact jobs by seed band, then data source, then paired checkpoint."""
    ev = design["evaluation"]
    games = len(ev["lengths"]) * ev["per_length"] * 2
    number = 0
    bands = (0, design["initial"], design["common"], len(design["seeds"]))
    for band, (lo, hi) in enumerate(pairwise(bands), 1):
        for source in ("pure", "relabel", "imitate"):
            for index in range(lo, hi):
                for name in design[source]:
                    if band == 3 and name not in (design["primary"], design["replication"]):
                        continue
                    start, arm = name.split("-")
                    number += 1
                    mid = arm in "ABCDEF" and start != "random"
                    parent = {"C": "A", "D": "B"}.get(arm)
                    yield {
                        "number": number,
                        "run_id": f"{name}-{index+1:02d}",
                        "band": band,
                        "seed_index": index + 1,
                        "seed": design["seeds"][index],
                        "start": start,
                        "arm": arm,
                        "block_one": source,
                        "parent_games": f"{start}-{parent}-{index+1:02d}" if parent else "",
                        "output": "tokens" if arm in "BDF" else "head",
                        "update": {"H": "heads", "X": "full"}.get(arm, "lora"),
                        "search": "gumbel" if arm == "G" else "puct",
                        "endpoint_games": games * len(ev["settings"]) * 2 * 2,
                        "interim_games": games * 2 if mid else 0,
                    }


def render(design):
    """Serialize a stable CSV. Keep field order fixed for human review and diffs."""
    rows = list(schedule(design))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


if __name__ == "__main__":
    (HERE / "jobs.csv").write_text(render(read_design()), encoding="utf-8", newline="\n")
