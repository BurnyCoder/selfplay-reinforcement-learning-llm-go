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
        name = "Post-trained Qwen, Go heads" if pilot else match["label"]
        folder = "head-to-head" if pilot else match["id"]
        yield name, f"reports/experiments/{folder}/experiment.md", match["scores"]["puct"]
    for run, key in PLAYERS.items():
        name = {"az": "English + token probabilities", "terminal": "Proven pass targets",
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
    lines = [headline, "",
             (f"Can Qwen get better at {CFG['size']}×{CFG['size']} Go by playing both sides, without expert games? "
              "We compare each trained player with **the same Qwen before Go training**. "
              f"Each side gets {CFG['trials']} search simulations per move. "
              "The players swap colors on every opening. [Match rules](reports/language-protocol.md#question-and-decision)"), "",
             "| Player after self-play | Trained wins | Draws | Starting wins | Result |",
             "|---|---:|---:|---:|---|"]
    for title, url, s in rows:
        player = f"[{title}]({url})"
        if s is None:
            lines.append(f"| {player} | — | — | — | **Pending** |")
            continue
        w, d, loss = s["wins"], s["draws"], s["losses"]
        if w+d+loss != s["games"]:
            raise ValueError("Incomplete checkpoint comparison")
        result = "Lost" if w < loss else "Tied" if w == loss else "Won" if 2*w > s["games"] else "Led without majority"
        lines.append(f"| {player} | **{w}** | {d} | {loss} | {result} |")
    _, scores = pilot_scores(data)
    before, after = [scores["puct"][stage]["opponents"]["uniform"] for stage in ("start", "final")]
    lines += ["", (f"**Against random legal moves**, the post-trained pilot won {before['wins']}/{before['n']} "
                   f"games before Go training and {after['wins']}/{after['n']} after it, with search in both cases. "
                   "[Direct play and bot results](#all-checkpoint-comparisons)"), "",
              ("We tested [two Qwen releases](reports/state-of-the-art-review.md#the-two-qwen-releases). "
               "Base comes from pretraining alone. The post-trained version went through an additional training stage "
               "before our study. Both pilots added **Go heads**, two layers that score moves and predict the winner. "
               "The pilots used different training budgets and openings, so we cannot rank the two releases.")]
    return "\n".join(lines)


def examples(data):
    """Distinguish a known terminal result from an unknown continuation."""
    if not data.get("late_passes"):
        return ""
    record = data["late_passes"]
    cases = {case["status"]: case for case in record["cases"]}
    avoided, missed, ended = cases["Avoided a loss"], cases["Missed a win"], cases["Lost by passing"]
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
    lines = [("The post-trained pilot faced the same opponents on the same openings before and after training. "
              "Each entry gives **Qwen wins / games**. The first pair of columns uses Qwen with search. "
              "The last pair uses its policy directly. The opponent keeps its own rules."), "",
             "| Fixed opponent | Before, search | After, search | Before, direct | After, direct |",
             "|---|---:|---:|---:|---:|"]
    wins = {}
    for k, label in names.items():
        pairs = [scores[mode][stage]["opponents"][k]
                 for mode in ("puct", "direct") for stage in ("start", "final")]
        wins[k] = [r["wins"] for r in pairs]
        lines.append("| "+label+" | "+" | ".join(f"{r['wins']}/{r['n']}" for r in pairs)+" |")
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
