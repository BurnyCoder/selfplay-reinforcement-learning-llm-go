"""Tactical examples in checkpoint games, using only legal next boards and actual decisions.

[Rules 6–7](https://tromp.github.io/go.html) determine immediate captures.
See reports/reviews/26-captures.md for selection, denominators and limitations.
"""
from .first_moves import validate_choice
from .go import coordinate, replay
from .head_to_head import MODES


def gains(s):
    """Count opposing stones that each move removes, without credit for territory."""
    other = int(s.turn==1)
    n = s.stones[other].bit_count()
    return {a:n-stones[other].bit_count() for a,stones in s.placements.items()}


def scan(d):
    """Choose cases by board outcomes alone so a small or negative return cannot hide a game."""
    keys = ("turns","available","taken","stones","suicides","removed")
    counts = {m:{k:dict.fromkeys(keys,0) for k in ("initial","trained")} for m in MODES}
    largest, examples = {"win":0,"loss":0}, {}
    for j,g in enumerate(d["games"]):
        h = d["openings"][g["opening_id"]]
        s = replay(d["size"],h)
        for i,a in enumerate(g["moves"][len(h):],len(h)+1):
            trained = s.turn==g["color"]
            row = counts[g["mode"]]["trained" if trained else "initial"]
            options = gains(s)
            best = max(options.values())
            after = s.play(a)
            own = int(s.turn==-1)
            lost = s.stones[own].bit_count()+int(a!=s.pass_move)-after.stones[own].bit_count()
            row["turns"] += 1
            row["available"] += best>0
            row["taken"] += options[a]>0
            row["stones"] += options[a]
            row["suicides"] += lost>0
            row["removed"] += lost
            if trained and g["mode"]=="puct":
                # Strict updates preserve the first occurrence of a tie in game and move order.
                if g["points"]==1 and options[a]>largest["win"]:
                    largest["win"],examples["win"] = options[a],(j,i)
                if g["points"]==0 and not options[a] and best>largest["loss"]:
                    largest["loss"],examples["loss"] = best,(j,i)
            s = after
        if (g["moves"][:len(h)]!=h or not s.done or s.margin!=g["margin"]
                or (1+s.winner*g["color"])/2!=g["points"]):
            raise ValueError("Invalid game for capture analysis")
    return counts,examples


def describe(d,roots):
    """Check all choices again using the saved game sequence and the hash-bound search records."""
    counts, wanted = scan(d)
    if set(wanted)!=set(roots):
        raise ValueError("Wrong set of capture examples")
    examples = {}
    for outcome,(j,ply) in wanted.items():
        g,r = d["games"][j],roots[outcome]
        s = replay(d["size"],g["moves"][:ply-1])
        a = g["moves"][ply-1]
        if (r["game"],r["ply"],r["role"],s.turn)!=(j,ply,"player",g["color"]):
            raise ValueError("Wrong capture decision or actor")
        validate_choice(s,r,d["trials"],a)
        options = gains(s)
        # Dictionary iteration follows board index, with pass last.
        alt = max(options,key=options.get) if outcome=="loss" else a
        examples[outcome] = {"game":j,"opening":g["opening_id"]+1,"ply":ply,"length":len(g["moves"]),
            "color":"Black" if s.turn==1 else "White", "outcome":outcome,"margin":g["margin"]*s.turn,
            "board":list(s.rows),"prompt":s.prompt,"value":r["value"],"counts":r["visits"],
            "played":choice(s,a,r,options), "capture":choice(s,alt,r,options),
            "actual":list(s.play(a).rows), "alternative":list(s.play(alt).rows)}
    return {"counts":counts,"examples":examples}


def choice(s,a,r,options):
    """A missing estimate is different from the return for a draw."""
    n = r["visits"][a]
    return {"name":coordinate(s.size,a),"action":a,"p":r["policy"][a],"visits":n,
            "q":r["q"][a] if n else None,"stones":options[a]}


def decision(x):
    """Use probabilities and visits to describe what the player actually did."""
    ret = "no return estimate" if x["q"] is None else f"mean return {x['q']:+.3f}"
    visits = "visit" if x["visits"]==1 else "visits"
    return f"{x['name']} ({x['p']:.2%} prior, {x['visits']} {visits}, {ret})"


def note(r):
    """A local counterfactual ends after one legal move. Never predict the alternative game's score."""
    loc = f"Opening {r['opening']}, {r['color']}, move {r['ply']}"
    a,c = r["played"],r["capture"]
    count = f"{c['stones']} opposing stone"+("s" if c["stones"]!=1 else "")
    if r["outcome"]=="win":
        description = f"Qwen took {count} with {decision(a)}."
    else:
        description = f"Qwen played {decision(a)}. Playing {decision(c)} would have taken {count}."
    end = "won" if r["outcome"]=="win" else "lost"
    return f"{loc}. {description} The trained player {end} by {abs(r['margin'])} after {r['length']} moves."


def table(d):
    """Keep both modes and players, including turns with no legal capture."""
    if not (data:=d.get("captures")):
        return []
    lines = ["## Capture decisions","",
             ("The following examples use the trained player with search. We chose the largest capture made "
             "in a win and the largest available capture left on the board when no stone was taken in a loss. "
             "We checked only the immediate board change. Taking more stones need not improve the final result. "
             "[Selection and limitations](../../reviews/26-captures.md) · "
             f"[Saved outputs](../../../results/first-moves/{d['id']}.json)."),""]
    for key in ("win","loss"):
        r = data["examples"].get(key)
        lines.extend([f"**{key.title()}** · "+(note(r) if r else "No qualifying move."),""])
    lines += [("Counts use all turns after the opening, including passes. A capture opportunity means at least "
              "one legal move removes an opposing stone. The same capture can be available on successive "
              "turns. A self-capture includes the new stone. Each player "
              "faces different positions. Longer games contribute more turns."),"",
              "| Mode | Player | Turns | Captures / opportunities | Stones taken | Self-captures | Own stones removed |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for mode,sides in data["counts"].items():
        label = "Search" if mode=="puct" else "Direct"
        for player,x in sides.items():
            lines.append(f"| {label} | {player.title()} | {x['turns']} | {x['taken']}/{x['available']} | "
                         f"{x['stones']} | {x['suicides']} | {x['removed']} |")
    return lines
