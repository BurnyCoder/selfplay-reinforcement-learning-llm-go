"""Rebuild the independent review from archived CPU checks, without inference.

The dated snapshot stays separate from live progress. Source calculations are
in tests/test_independent_go.py, cpu_readout.py and independent_statistics.py.
"""
from math import isfinite

from .go import coordinate
from .records import read_json
from .registry import RESULTS, ROOT
from .verbal import NAME

CHECKS = RESULTS / "checks"
REVIEWS = ROOT / "reports/reviews"
PILOT = "dev-pilot-post-A-02"
BASE = "dev-control-base-A-03"
TIMING = "dev-timing9-post-A-01"
SOURCES = {
    PILOT: f"runs/{PILOT}", BASE: f"runs/{BASE}", TIMING: f"runs/{TIMING}",
    NAME: f"checks/{NAME}-first", "head-to-head": "checks/head-to-head",
    "matches": f"runs/{PILOT}", "dev-match-base": "challenges/dev-match-base",
}


def evidence(raw, cpu):
    """Reconcile the included archives, selection rules and all four prespecified readouts."""
    rows = raw["archives"]
    totals = raw["totals"]
    if ([r["archive"] for r in rows] != list(SOURCES)
            or any(sum(r[k] for r in rows) != v for k, v in totals.items())
            or any(r["played_known_loss"] != r["sampled_known_loss"] + r["greedy_known_loss"]
                   or not 0 <= r["max_visits_known_loss"] <= r["played_known_loss"] <= r["visited_second_pass"]
                   for r in rows)):
        raise ValueError("Inconsistent Go archive counts")
    first = read_json(CHECKS / f"{NAME}-first.json")
    opening = read_json(CHECKS / "language-opening.json")
    later = read_json(CHECKS / "language-late-passes.json")
    expected = [("start", opening["game"], 1)] + [
        ("first", case["game"], len(case["moves"])) for case in later["cases"]]
    cases = cpu["cases"]
    if (cpu["exports"] != first["exports"] or
            [(r["stage"], r["game"], r["ply"]) for r in cases] != expected):
        raise ValueError("Missing or mismatched CPU prediction")
    for r in cases:
        tv = r["policy_tv"], r["outcome_tv"]
        if (not all(0 <= v <= 1 for v in tv) or not 0 <= r["value_error"] <= 2
                or not isfinite(r["max_logit_error"])
                or r["flagged"] != (max(tv) > .05 or r["value_error"] > .1)):
            raise ValueError("Invalid CPU difference or screening flag")
    losses = [read_json(RESULTS / f"runs/{run}.json")["audit"]["replay"]
              for run in (TIMING, PILOT, BASE)] + [first["losses"]]
    return dict(totals, date="2026-12-29", cases=cases, losses=losses,
                matches=sum(r["games"] for r in rows[-3:]),
                updates=sum(r["steps"] for r in losses), draws=sum(r["examples"] for r in losses),
                max_error=max(r["maximum_error"]["loss"] for r in losses))


def readout_rows(d):
    """Show every discrepancy, including the raw logit scale before normalization."""
    for r in d["cases"]:
        yield [r["stage"], r["ply"], coordinate(9, r["saved_top"]), coordinate(9, r["cpu_top"]),
               *(f"{r[k]:.5f}" for k in ("policy_tv", "outcome_tv", "value_error", "max_logit_error")),
               "Yes" if r["flagged"] else "No"]


def render_review():
    """Refresh evidence tables, leaving the independent assessments and their citations intact."""
    from .reports import update

    raw = read_json(CHECKS / "independent-go.json")
    d = evidence(raw, read_json(CHECKS / "cpu-readout.json"))
    lines = ["| Archive | Games | Plies | Searched | Direct | Visited second pass | Played known loss |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in [*raw["archives"], raw["totals"]]:
        name = r.get("archive")
        label = f"[{name}](../../results/{SOURCES[name]}.json)" if name else "**Total**"
        lines.append(f"| {label} | {r['games']:,} | {r['plies']:,} | {r['searched']:,} | {r['direct']:,} | "
                     f"{r['visited_second_pass']:,} | {r['played_known_loss']:,} |")
    update(REVIEWS / "independent-go-search.md", "archive-counts", "\n".join(lines))
    lines = ["| Adapter | Ply | Saved top | CPU top | Move TV | Outcome TV | Value error | Max logit error | Flag |",
             "|---|---:|---|---|---:|---:|---:|---:|---|"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in readout_rows(d)]
    update(REVIEWS / "independent-readout.md", "readout", "\n".join(lines))
    lines = ["| Retained trajectory | Steps | Training draws | Largest absolute difference in mean loss |",
             "|---|---:|---:|---:|"]
    labels = ("Post-trained timing", "Post-trained pilot", "Base control", "Language block one")
    for label, run, loss in zip(labels, (TIMING, PILOT, BASE, NAME), d["losses"], strict=True):
        lines.append(f"| [{label}](../../results/{SOURCES[run]}.json) | {loss['steps']} | "
                     f"{loss['examples']:,} | {loss['maximum_error']['loss']:.3g} |")
    update(REVIEWS / "independent-architecture.md", "losses", "\n".join(lines))
    update(REVIEWS / "independent-audit.md", "counts",
           f"Independent replay covered **{d['games']:,} complete games** and {d['plies']:,} plies, including "
           f"{d['matches']:,} match games. The [loss checks](independent-architecture.md) covered "
           f"{d['updates']:,} retained optimizer steps and {d['draws']:,} training draws. "
           f"The largest absolute difference in mean loss was {d['max_error']:.3g}.\n\n"
           f"At {d['visited_second_pass']:,} searched roots, search visited a game-ending pass. "
           f"The recorded signed return agreed with the referee in every case. The player chose a known "
           f"losing pass despite a legal placement on {d['played_known_loss']:,} turns. "
           f"Of these, {d['sampled_known_loss']:,} were sampled from visit counts and "
           f"{d['greedy_known_loss']:,} came from the maximum-visit rule. "
           f"Across both rules, {d['max_visits_known_loss']:,} of those passes had or tied for the most visits. "
           "[Counts and source hashes](../../results/checks/independent-go.json)")
    return d
