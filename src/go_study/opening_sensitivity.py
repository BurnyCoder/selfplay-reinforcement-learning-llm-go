"""Descriptive opening variation for a fixed checkpoint pair. Never a training-seed test."""
from collections import Counter, defaultdict


def band(groups):
    """Exact percentile endpoints under resampling *within* groups of equal opening length.

    https://stat.ethz.ch/R-manual/R-devel/library/boot/html/boot.html describes strata.
    Convolve integer multiplicities so small-sample ties need no Monte Carlo approximation.
    Each opening has two games and each game is worth zero, one or two half-points.
    """
    totals = Counter({0:1})
    n = 0
    for group in groups:
        n += len(group)
        for _ in group:
            following = Counter()
            for s,count in totals.items():
                for x in group:
                    following[s+x] += count
            totals = following

    def percentile(k):
        """First attainable sum with cumulative probability at least k/40."""
        mass = 0
        for s in sorted(totals):
            mass += totals[s]
            if 40*mass>=k*totals.total():
                return 100*s/(4*n)
        raise ValueError("Empty resampling distribution")

    return percentile(1),percentile(39)


def paired(d):
    """Both colors and both inference modes share each selected opening.

    Pairing semantics follow https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    Compute the paired difference *before* resampling to preserve the covariance.
    """
    values = {(r["mode"],r["opening_id"],r["color"]):int(2*r["points"]) for r in d["games"]}
    if not d["openings"] or len(values)!=4*len(d["openings"]) or len(values)!=len(d["games"]):
        raise ValueError("Incomplete or repeated opening pair")
    scores = {k:defaultdict(list) for k in ("puct","direct","difference")}
    for i,opening in enumerate(d["openings"]):
        a,b = (sum(values[m,i,c] for c in (1,-1)) for m in ("puct","direct"))
        for k,x in (("puct",a),("direct",b),("difference",a-b)):
            scores[k][len(opening)].append(x)
    return {k:(100*sum(map(sum,g.values()))/(4*len(d["openings"])),*band(g.values())) for k,g in scores.items()}


def table(d):
    """Avoid interpreting the percentile range as uncertainty across different training seeds."""
    lines = ["## Sensitivity to the opening sample","",
             "| Trained player | Observed | Central 95% of resampled scores |","|---|---:|---:|"]
    data = paired(d)
    for k,name in (("puct","Search"),("direct","Direct"),("difference","Search minus direct")):
        x,lo,hi = data[k]
        unit = " pp" if k=="difference" else "%"
        span = f"{lo:.2f} to {hi:.2f}{unit}" if lo!=hi else f"Constant at {lo:.2f}{unit}"
        lines.append(f"| {name} | {x:.2f}{unit} | {span} |")
    lines.extend(["",("The [calculation](../../reviews/20-opening-sensitivity.md) resamples whole openings "
                      "within each length, retaining both colors and modes. The difference is in percentage "
                      "points (pp). Constant scores mean reweighting these openings cannot change the result. "
                      "These descriptive ranges do not cover unseen positions or training seeds.")])
    return lines
