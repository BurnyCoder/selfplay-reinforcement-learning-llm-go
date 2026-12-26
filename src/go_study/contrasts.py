"""Plain-language register of matched comparisons, estimated from verified seed outcomes only."""
from .ledger import MODES, PANELS
from .registry import DESIGN

FIELDS = ("start","final","first_delta","delta")


def decisions(results):
    """Report one confirmatory outcome and the matched, descriptive replication separately."""
    lines = ["| Arm | Successes / observed | Possible final successes | Exact 95% interval | One-sided p | Status |",
             "|---|---:|---:|---:|---:|---|"]
    for arm,item in results.items():
        low,high = item["bounds"]
        ci = item["interval"]
        interval = f"{100*ci[0]:.2f}% to {100*ci[1]:.2f}%" if ci else "Pending"
        test = "—" if arm!=DESIGN["primary"] else "Pending" if item["p"] is None else f"{item['p']:.6g}"
        lines.append(f"| {arm} | {item['successes']} / {item['observed']} | {low} to {high} | "
                     f"{interval} | {test} | {item['verdict']} |")
    return "\n".join(lines)


def thresholds(arms):
    """Use the unrounded flags computed from each run. Include unfavorable changes in the denominator."""
    if not arms:
        return "Pending. No study seed has a verified before-and-after evaluation."
    lines = ["| Arm | Mode | Panel | Seeds | Gain >0 | Gain ≥5 | Gain ≥10 |","|---|---|---|---:|---:|---:|---:|"]
    for arm,record in arms.items():
        for key,mode in MODES.items():
            for panel,label in PANELS.items():
                flags = record["counts"][key][panel]
                lines.append(f"| {arm} | {mode} | {label} | {record['seeds']} | {flags['positive']} | "
                             f"{flags['ge5']} | {flags['ge10']} |")
    return "\n".join(lines)


def differences(contrasts):
    """Show each paired seed even when the interval is withheld for an incomplete comparison."""
    def estimate(item,key):
        row = item["effects"].get(key)
        if not row:
            return "—"
        low,high = row["interval"]
        return f"{row['mean']:+.2f} [{low:+.2f}, {high:+.2f}]"

    labels = "Start | Final | Gain after block one | Final gain |"
    lines = ["| Difference | Paired / planned | "+labels,"|---|---:|---:|---:|---:|---:|"]
    individual = []
    for key,item in contrasts.items():
        means = " | ".join(estimate(item,k) for k in FIELDS)
        lines.append(f"| {key} | {len(item['matched'])} / {item['expected']} | {means} |")
        for row in item["per_seed"]:
            values = " | ".join(f"{row[k]:+.2f}" if k in row else "—" for k in FIELDS)
            individual.append(f"| {key} | {row['seed']} | {values} |")
    if individual:
        lines.extend(["","## Individual differences","","| Difference | Seed | "+labels,
                      "|---|---:|---:|---:|---:|---:|",*individual])
    return "\n".join(lines)


def report(data):
    """One reproducible public report. Pilot outcomes cannot supply any entry here."""
    ev = DESIGN["evaluation"]
    return f"""# Do the same training seeds improve?

[Protocol](preregistration.md#decision-and-uncertainty) · [Study plan](plan.md) · [Individual runs](experiments/experiments.md) · [Exact values and missing seed IDs](../results/study.json) · [Analysis](../src/go_study/analysis.py)

## Preregistered test

A win counts one point, a draw half and a loss zero. A success means the final player gains at least {ev['threshold_pp']} percentage points over its own starting score without search against the tactical bot and classical Monte Carlo tree search. The possible count spans all missing seeds failing through all succeeding. Only the Base A row receives the [exact one-sided binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) against one half. Both intervals estimate the probability of success for a fresh training seed on this fixed evaluation panel. An incomplete primary arm has no verdict.

{decisions(data['decisions'])}

## Threshold counts

Each cell counts training seeds. A seed can meet several thresholds. All gains are in percentage points before rounding. Four bots adds the uniform and eye-avoiding random opponents. The largest panel averages both KataGo settings before combining the five opponents. The additional thresholds and panels are descriptive.

{thresholds(data['arms'])}

## Paired differences

Read each row as the first entry minus the second. Start and final compare absolute scores. A gain compares changes from each player's own starting point. For example, the final gain difference is $(L_{{final}}-L_{{start}})-(R_{{final}}-R_{{start}})$, where $L$ and $R$ are the two players. Search minus direct compares a player with itself at the same checkpoints. Other comparisons use direct play. All rows use the primary opponent pair.

B minus A compares token scores with the Go head after pure self-play. D minus C repeats that comparison with expert relabeling, and F minus E with imitation. C through F also have matched pure comparisons. The first-block column applies to these interface and expert comparisons. Every other cell without a planned or complete estimate is marked with a dash.

Values are mean differences in percentage points with descriptive [paired percentile intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). We resample complete training seed pairs {ev['bootstrap']:,} times with seed {ev['bootstrap_seed']} and show 95% intervals only at the planned pair count. Few pairs limit precision. The last table appears when at least one pair is complete. These comparisons cannot change the primary verdict. [Independent implementation check](../tests/test_contrasts.py)

{differences(data['contrasts'])}
"""
