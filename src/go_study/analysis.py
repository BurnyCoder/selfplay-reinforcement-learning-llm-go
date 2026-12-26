"""Scores from paired games and inference across independent training seeds.

The preregistration specifies the estimand, sample size and distinction between
repeatable improvement, average gain and absolute strength. All scores are percentages.
"""
from collections import defaultdict
from math import isclose
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from .registry import DESIGN, jobs

EV = DESIGN["evaluation"]
SETTINGS = EV["settings"]


def panels(scores):
    """Average strengths within KataGo first so it counts as one opponent."""
    result = {"primary": mean(scores[k] for k in SETTINGS[:2])}
    if set(scores) == set(SETTINGS):
        result["four"] = mean(scores[k] for k in SETTINGS[:4])
        kata = mean(scores[k] for k in SETTINGS[4:])
        result["five"] = (4*result["four"] + kata)/5
    elif set(scores) != set(SETTINGS[:2]):
        raise ValueError("Incomplete panel")
    return result


def aggregate(rows, plan, excluded=()):
    """Check all pairing fields before scoring. The sensitivity subset never replaces a game."""
    keys = {x["match_seed"]: x for x in plan}
    if len(keys) != len(plan):
        raise ValueError("Duplicate scheduled game")
    by_bot = defaultdict(lambda: {"black":[], "white":[]})
    for game in rows:
        scheduled = keys.pop(game["match_seed"], None)
        if scheduled is None or any(game[k] != v for k,v in scheduled.items()):
            raise ValueError("Repeated or mismatched game")
        if game["points"] not in (0,0.5,1) or game["color"] not in (-1,1):
            raise ValueError("Invalid match result")
        if game["opening_id"] not in excluded:
            by_bot[game["opponent"]]["black" if game["color"]==1 else "white"].append(game["points"])
    if keys:
        raise ValueError("Missing game")
    opponents = {}
    for bot, colors in by_bot.items():
        scores = colors["black"] + colors["white"]
        if not scores or len(colors["black"]) != len(colors["white"]):
            raise ValueError("Unbalanced colors")
        opponents[bot] = {"n": len(scores), "points": sum(scores), "score": 100*sum(scores)/len(scores),
                          "wins": scores.count(1), "draws": scores.count(.5), "losses": scores.count(0),
                          **{k:100*sum(x)/len(x) for k,x in colors.items()}}
    scores = {k:v["score"] for k,v in opponents.items()}
    return {"n": sum(x["n"] for x in opponents.values()), "opponents": opponents,
            "panels": panels(scores) if scores else {}}


def gains(start, final):
    """Use unrounded differences. The thresholds are nested and evaluated on the same games."""
    if start.keys() != final.keys():
        raise ValueError("Different panels")
    result = {}
    for k in start:
        difference = final[k]-start[k]
        result[k] = {"start": start[k], "final": final[k], "delta": difference,
                     "positive": difference > 0, "ge5": difference >= EV["threshold_pp"],
                     "ge10": difference >= 10}
    return result


def checked_panels(score,settings,openings):
    """Rebuild published percentages from wins and draws even without the full match archive."""
    expected = 2*openings
    if score["n"]!=expected*len(settings) or set(score["opponents"])!=(set(settings) if expected else set()):
        raise ValueError("Wrong number of opponent games")
    values = {}
    for bot,row in score["opponents"].items():
        counts = [row[k] for k in ("wins","draws","losses")]
        if (any(type(x) is not int or x<0 for x in counts) or sum(counts)!=expected
                or row["n"]!=expected or row["points"]!=row["wins"]+0.5*row["draws"]):
            raise ValueError("Inconsistent match counts")
        values[bot] = 100*row["points"]/expected
        if (row["score"]!=values[bot] or not all(0<=row[k]<=100 for k in ("black","white"))
                or not isclose((row["black"]+row["white"])/2,values[bot],rel_tol=0,abs_tol=1e-12)):
            raise ValueError("Score disagrees with colors or points")
    actual = panels(values) if values else {}
    if actual!=score["panels"]:
        raise ValueError("Mismatched opponent averages")
    return actual


def check_panel_summary(job,ev):
    """Check both the original and restricted results before rendering public tables.

    The full release check in evidence.audit_evaluation also replays the games and
    tests membership of each pair. A consistent aggregate alone cannot show that.
    """
    openings = len(EV["lengths"])*(1 if job.pilot else EV["per_length"])
    excluded = ev["overlap"]["families"]
    if (excluded!=sorted(set(excluded)) or not set(excluded)<=set(range(openings))
            or ev["overlap"]["remaining"]!=openings-len(excluded)):
        raise ValueError("Incorrect opening denominator")
    scheduled = openings*2*(4*len(SETTINGS)+(2 if job.interim_games else 0))
    if ev["run_id"]!=job.run_id or ev["executed"]!=scheduled or ev["scheduled"]!=scheduled:
        raise ValueError("Incorrect run identity or game count")
    for section,key,n in (("scores","gains",openings),("sensitivity","sensitivity_gains",openings-len(excluded))):
        modes = ev[section]
        if set(modes)!={"puct","direct"} or set(ev[key])!=set(modes):
            raise ValueError("Missing or unexpected play mode")
        for mode,checkpoints in modes.items():
            stages = {"start","final"}
            if mode=="direct" and job.interim_games:
                stages.add("first")
            if set(checkpoints)!=stages:
                raise ValueError("Missing or unexpected checkpoint")
            scores = {k:checked_panels(v,SETTINGS[:2] if k=="first" else SETTINGS,n)
                      for k,v in checkpoints.items()}
            if ev[key][mode]!=gains(scores["start"],scores["final"]):
                raise ValueError("Incorrect gain or threshold decision")


def decision(successes, confirm=True):
    """One exact upper tail and a separate two-sided Clopper–Pearson interval at completion.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    """
    required = len(DESIGN["seeds"])
    n, k = len(successes), sum(successes)
    if n > required or any(type(s) is not bool for s in successes):
        raise ValueError("Expected one binary outcome per independent seed")
    out = {"observed": n, "successes": k, "bounds": [k,k+required-n], "interval": None, "p": None,
           "verdict": "pending" if confirm else "descriptive"}
    if n == required:
        out["interval"] = list(binomtest(k,n).proportion_ci(confidence_level=1-EV["alpha"], method="exact"))
        if confirm:
            out["p"] = float(binomtest(k,n,0.5,alternative="greater").pvalue)
            out["verdict"] = "confirmed" if out["p"] < EV["alpha"] else "unconfirmed"
    return out


def bootstrap(left, right):
    """Percentile interval on matched differences. The unit resampled is a complete seed pair.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    """
    if not len(left) or len(left) != len(right):
        raise ValueError("Incomplete pair")
    diffs = np.subtract(left, right, dtype=np.float64)
    if not np.isfinite(diffs).all():
        raise ValueError("Nonfinite effect")
    rng = np.random.default_rng(EV["bootstrap_seed"])
    means = rng.choice(diffs, size=(EV["bootstrap"], len(diffs))).mean(axis=1)
    return {"pairs":len(diffs), "mean":float(diffs.mean()),
            "interval":np.quantile(means, [EV["alpha"]/2,1-EV["alpha"]/2]).tolist()}


def study(evaluations):
    """Build the prespecified contrasts from verified study summaries, omitting pilots.

    Input is keyed by registered run ID. Missing pairs remain visible. Show intervals
    only at the fixed pair count so an early noisy estimate cannot trigger stopping.
    """
    table = defaultdict(dict)
    registered = jobs()
    if set(evaluations).difference(j.run_id for j in registered):
        raise ValueError("Unexpected evaluation outside the study register")
    for job in registered:
        if job.run_id in evaluations:
            report = evaluations[job.run_id]
            if report["run_id"] != job.run_id or report["scheduled"] != job.games:
                raise ValueError("Wrong result for registered assignment")
            table[f"{job.start}-{job.arm}"][job.seed] = report
    summary = {}
    for arm, runs in list(table.items()):
        counts = {}
        for mode in ("puct","direct"):
            counts[mode] = {panel:{rule:sum(r["gains"][mode][panel][rule] for r in runs.values())
                                    for rule in ("positive","ge5","ge10")}
                            for panel in ("primary","four","five")}
        summary[arm] = {"seeds":len(runs), "counts":counts}
    decisions = {arm:decision([r["gains"]["direct"]["primary"]["ge5"] for r in table[arm].values()],
                              confirm=arm==DESIGN["primary"]) for arm in (DESIGN["primary"],DESIGN["replication"])}
    effects = {}

    def compare(key, left, right, m1, m2, n, interim=False):
        pairs = [s for s in DESIGN["seeds"][:n] if s in table[left] and s in table[right]]
        fields = ["start","final","delta"]+(["first_delta"] if interim else [])
        output = {"matched":pairs,"expected":n,"effects":{},
                  "missing":[s for s in DESIGN["seeds"][:n] if s not in pairs],
                  "per_seed":[{"seed":s} for s in pairs]}

        def values(arm, mode, field):
            def metric(record):
                point = record["gains"][mode]["primary"]
                if field == "first_delta":
                    return record["scores"][mode]["first"]["panels"]["primary"]-point["start"]
                return point[field]
            return [metric(table[arm][s]) for s in pairs]

        # A contrast of gains subtracts each arm's own starting score before matching.
        # Publish incomplete sets explicitly, with intervals only at the registered sample size.
        for field in fields:
            a,b = values(left,m1,field),values(right,m2,field)
            for row,x,y in zip(output["per_seed"],a,b,strict=True):
                row[field] = x-y
            if len(pairs)==n:
                output["effects"][field] = bootstrap(a,b)
        effects[key] = output

    for start in DESIGN["order"]:
        for arm, reference in [("A","random-A"),("X","random-X"),("A","H"),("A","X"),("B","A"),
                               ("G","A"),("C","A"),("D","B"),("E","A"),("F","B"),("D","C"),("F","E")]:
            left = f"{start}-{arm}"
            right = reference if "-" in reference else f"{start}-{reference}"
            compare(left+" minus "+right, left, right, "direct","direct", DESIGN["common"],arm in "BCDEF")
    for arm in DESIGN["pure"]+DESIGN["relabel"]+DESIGN["imitate"]:
        n = len(DESIGN["seeds"]) if arm in ("post-A","base-A") else DESIGN["common"]
        compare(arm+" search minus direct",arm,arm,"puct","direct",n)
        if arm.startswith("post-"):
            compare(arm+" minus base-"+arm[-1],arm,"base-"+arm[-1],"direct","direct",n)
    return {"arms":summary, "decisions":decisions, "contrasts":effects}
