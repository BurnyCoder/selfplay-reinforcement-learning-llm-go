"""Display the follow-up players without adding any of them to the registered seed count."""
from .challenges import choose_repeat, majority
from .duel_report import write


def verdict(records):
    """Distinguish a majority of outright wins from a majority of available points."""
    repeat = choose_repeat(records)
    if repeat is None:
        return "No searched majority for a trained player in the completed follow-ups."
    if records[-1]["id"]!=repeat.name:
        return f"{repeat.label.removesuffix(' (repeat)')} won a searched majority. The reserved repeat is pending."
    outcome = "repeated" if majority(records[-1]) else "did not repeat"
    return (f"{repeat.label.removesuffix(' (repeat)')} {outcome} its searched majority on new openings. "
            "Both sets concern the same training seed.")


def record(s):
    """Compact W/D/L in a fixed order, always from the trained player's perspective."""
    return "/".join(str(s[k]) for k in ("wins","draws","losses"))


def summary(records):
    """Reuse the same short statement across model cards and project status pages."""
    r = records[-1]
    s,t = r["scores"]["puct"],r["scores"]["direct"]
    return (f"**Latest head-to-head** · {r['label']} against its own start. "
            f"Wins/draws/losses with search {record(s)} ({s['score']:.2f}% of points), "
            f"without search {record(t)} ({t['score']:.2f}%). "+verdict(records))


def report(records,folder):
    """Print all results and retain a reproducible experiment folder for each match series."""
    lines = ["| Trained checkpoint | Updates | Searched W/D/L | Points | Direct W/D/L | Points |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in records:
        write(row,folder/row["id"])
        a,b = row["scores"]["puct"],row["scores"]["direct"]
        lines.append(f"| [{row['label']}](experiments/{row['id']}/experiment.md) | {row['updates']:,} | "
                     f"{record(a)} | {a['points']:g}/{a['games']} | {record(b)} | {b['points']:g}/{b['games']} |")
    return ("### Follow-up results against the starting weights\n\n"
            "Wins, draws and losses refer to the trained player. A draw earns half a point. "
            "Each new pair uses both colors on the same board. Only a repeat uses the reserved openings.\n\n"
            +"\n".join(lines))


def manuscript(p,records,assets):
    """One figure for each new comparison keeps paired results legible in the PDF."""
    for r in records:
        p.page("Appendix   /   Self-play and equal search")
        p.head(r["label"]+" against its own starting weights")
        p.p(f"The candidate has received {r['updates']:,} updates. "
            f"Both players use {r['trials']} search simulations per move, then both play directly. "
            "Each opening appears once per color in each mode. We count a win only when the "
            "trained player finishes ahead under the referee [20].")
        p.figure(assets/(r["id"]+".png"),564/1440)
        rows = []
        for key,label in (("puct","Search"),("direct","Direct")):
            s,t = r["scores"][key],r["sensitivity"][key]
            n = s["games"]//2
            rows.append([label,record(s),f"{s['black']:g}/{n}",f"{s['white']:g}/{n}",
                         f"{s['score']:.2f}%",f"{t['points']:g}/{t['games']}" if t["games"] else "n/a"])
        p.table(["Mode","W/D/L","Black pts","White pts","Score","Filtered pts"],rows,
                [.16,.16,.17,.17,.15,.19])
        p.p("The score counts a draw as half a point. Filtered points exclude training-overlap "
            f"families and retain {r['overlap']['remaining']} of {len(r['openings'])} paired openings. "
            "The main comparison retains every game [20].")
        if r.get("first_moves"):
            from .first_moves import note as opening_note

            p.p(opening_note(r["first_moves"])+" A move cannot explain a game on its own [20].",9.1)
        if cases:=r.get("captures",{}).get("examples"):
            from .captures import note as capture_note

            p.p("Extremes from searched games. "+" ".join(capture_note(c) for c in cases.values())+
                " Only the immediate captures are known for unplayed alternatives.",8.8)
        p.head("Scope of the result",12)
        p.p(verdict(records)+" This comparison was added after the initial pilot loss. "
            "It cannot establish strength across training seeds or replace the registered transfer test. "
            "Comparisons across language releases also differ in development seed. The two training "
            "durations for the post-trained pilot share a trajectory [16][20].")
