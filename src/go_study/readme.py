"""Build the README's comparison from archived scores. Never load a model or play a game."""
import re

from .az_report import PLAYERS, link
from .registry import DESIGN, ROOT
from .verbal import CFG


def comparisons(data):
    """Keep distinct training trajectories, panels and repetitions on separate rows."""
    for match in [data["duel"], *data.get("challenges", [])]:
        if match["trials"] != CFG["trials"] or match["size"] != CFG["size"]:
            raise ValueError("A different search or board budget needs a separate table")
        pilot = match is data["duel"]
        name = "Post-trained" if pilot else "Base" if match["key"] == "base" else match["label"]
        folder = "head-to-head" if pilot else match["id"]
        yield name, f"reports/experiments/{folder}/experiment.md", match["scores"]["puct"]
    for run, key in PLAYERS.items():
        name = {"az": "English", "terminal": "Proven pass targets",
                "numbers": "Written scores"}[key]
        panels = data.get(key, {}).get("evaluation", {}).get("panels", {})
        if key == "az" and not panels:
            yield name, link(run), None
        for label in ("primary", "repeat"):
            if label in panels:
                yield name+(" (repeat)" if label == "repeat" else ""), link(run), panels[label]["scores"]


def verdict(data):
    """Use outright wins for the screen. A missing measurement never counts as a loss."""
    if not data.get("duel"):
        return "Head-to-head results pending."
    rows = list(comparisons(data))
    played = [s for _, _, s in rows if s]
    if all(s["losses"] > s["wins"] for s in played):
        headline = "**No trained player has won a match against its own starting model with equal search.**"
        if len(played) == 2 and data.get("challenges") and data["challenges"][0]["key"] == "base":
            post, base = played
            if post["losses"] == post["games"] and not base["draws"]:
                headline = ("**Both trained pilots lost to their own starting models.** "
                            f"With equal search, post-trained Qwen lost all {post['games']} games. "
                            f"Base Qwen won {base['wins']} and lost {base['losses']}.")
    elif any(s["wins"]*2 > s["games"] for s in played):
        headline = ("**A trained checkpoint won a majority.** Check the separate repeat on new openings "
                    "before drawing a conclusion about that player.")
    else:
        headline = "**No trained checkpoint won a majority of its games.**"
    if any(s is None for _, _, s in rows):
        headline += " **The new English-language player has no match result yet.**"
    draw_note = "No searched head-to-head game ended in a draw. " if not any(s["draws"] for s in played) else ""
    lines = [headline, "",
             (f"Can Qwen get better at {CFG['size']}×{CFG['size']} Go by playing both sides, without expert games? "
              "We compare each trained player with **the same Qwen before Go training**. "
              f"Each side gets {CFG['trials']} search simulations per move. "
              f"The players swap colors on every opening. {draw_note}"
              "[Pilot match rules](reports/runs.md#head-to-head-priority) · "
              "[Language match rules](reports/language-protocol.md#question-and-decision)"), "",
             "| Qwen | Trained wins | Starting wins |", "|---|---:|---:|"]
    for title, url, s in rows:
        player = f"[{title}]({url})"
        if s is None:
            lines.append(f"| {player} | Pending | Pending |")
            continue
        w, d, loss = s["wins"], s["draws"], s["losses"]
        if w+d+loss != s["games"]:
            raise ValueError("Incomplete checkpoint comparison")
        if d:
            player += f" ({d} {'draw' if d == 1 else 'draws'})"
        lines.append(f"| {player} | **{w}** | {loss} |")
    _, scores = pilot_scores(data)
    before, after = [scores["puct"][stage]["opponents"]["uniform"] for stage in ("start", "final")]
    lines += ["", (f"**Against random legal moves**, the post-trained pilot won {before['wins']}/{before['n']} "
                   f"games before Go training and {after['wins']}/{after['n']} after it, with search in both cases. "
                   "[Direct play and bot results](#all-checkpoint-comparisons)"), "",
              ("We tested [two Qwen releases](reports/state-of-the-art-review.md#the-two-qwen-releases). "
               "Qwen describes Base as pretrained only and the other release as post-trained. "
               "Both pilots added two **Go heads**. One scores moves. The other estimates the signed game result "
               "for the player to move, with a draw worth zero. "
               "The pilots used different training budgets and openings, so we cannot rank the two releases.")]
    return "\n".join(lines)


def examples(data):
    """Distinguish a known terminal result from an unknown continuation."""
    if not data.get("late_passes"):
        return ""
    record = data["late_passes"]
    # az_late.surface checks the order against the game records. Captions are for display only.
    avoided, missed, ended = record["cases"]
    claim = re.search(r"\d+ extra points per pass", missed["answer"])
    if not claim or missed["passed"]["visits"] or ended["passed"]["visits"] <= ended["most_other"]:
        raise ValueError("Check the selected explanations and search visits before publishing")
    return (f"**Avoided an immediate loss.** {avoided['description']} The game continued. "
            "That does not establish a win.\n\n"
            f"**Missed a guaranteed win.** {missed['description']} None of the {record['trials']} simulations "
            f"tried passing. Qwen’s explanation claimed “{claim[0]}”. {missed['issue']}\n\n"
            f"**Played a losing move.** {ended['description']} "
            "Search correctly scored the loss but visited pass more often than any single placement.\n\n"
            "[![An avoided loss, a missed win and an actual loss by passing](docs/assets/late-passes.png)]"
            "(https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/#latePasses)")


def pilot_scores(data):
    """Use the precise trajectory from the original match for both fixed-opponent summaries."""
    source = data["duel"]["source"]
    pilot = next(x for x in data["runs"] if x["id"] == source)
    return source, pilot["evaluation"]["scores"]


def controls(data):
    """Preserve both modes for every bot so that small gains and regressions are equally visible."""
    if not data.get("duel"):
        return ""
    source, scores = pilot_scores(data)
    names = {"uniform": "Uniform legal moves", "tactical": "Tactical bot", "eye": "Eye-preserving bot",
             "uct": "Classical MCTS", **{k: f"KataGo, {k[4:]} visits" for k in DESIGN["evaluation"]["settings"]
                                      if k.startswith("kata")}}
    records = {k: [scores[mode][stage]["opponents"][k]
                   for mode in ("puct", "direct") for stage in ("start", "final")] for k in names}
    sizes = {r["n"] for row in records.values() for r in row}
    unit = f"wins in {next(iter(sizes))} games" if len(sizes) == 1 else "wins / games"
    lines = [(f"The post-trained pilot faced each opponent on the same openings. Read Qwen’s {unit} "
              "**before → after Go training**. In the search column Qwen uses MCTS. In direct play "
              "it uses its policy alone. Each opponent keeps its own rules."), "",
             "| Opponent | Search | Direct |", "|---|---:|---:|"]
    wins = {}
    for k, label in names.items():
        wins[k] = [r["wins"] for r in records[k]]
        a, b, c, d = [str(r["wins"]) if len(sizes) == 1 else f"{r['wins']}/{r['n']}" for r in records[k]]
        lines.append(f"| {label} | {a} → {b} | {c} → {d} |")
    start, final, direct_start, direct_final = wins.pop("uniform")
    note = (f"Against uniform play, wins went from **{start} to {final}** with search and "
            f"**{direct_start} to {direct_final}** without it. ")
    if not any(any(row) for row in wins.values()):
        note += "Neither version won against the other opponents. "
    lines += ["", (note+"This small panel cannot establish a general change in strength. "
                   f"[All games](reports/experiments/{source}/experiment.md#matched-evaluation) "
                   "· [Bot rules](src/go_study/bots.py) · [Evaluation settings](protocol/study.toml)")]
    return "\n".join(lines)


def render(data):
    """The normal publication and a README-only refresh share the same source records."""
    from .reports import update

    for key, build in (("verdict", verdict), ("turns", examples), ("fixed-controls", controls)):
        update(ROOT/"README.md", key, build(data))
