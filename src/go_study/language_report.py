"""Keep two control players and two output channels distinct on every public surface."""
import re

from .duel_report import pass_counts
from .go import KOMI, action, coordinate, verify_replay
from .language_probe import NAME_TEXT, STAGES, verify

STAGE = {"start":"Before Go training","first":"After the first block","final":"After the last block"}
LABELS = ("Winning pass taken","Winning pass missed","Capture missed in a loss")
TITLE = "What would Qwen say about this board?"
CAVEAT = ("These are new answers to a chat prompt. In the recorded games the Go heads and search "
          "chose the move without generating words. The answers cannot explain those historical decisions.")
PENDING = ("The separate language probe will ask the starting, first-block and final adapters for a single "
           "move with a short reason on each selected board. No answers are available yet.")


def baseline(data):
    """The actual random opponent samples fresh actions. The starting network is fixed."""
    pilot = next(r for r in data["runs"] if r["id"]==data["duel"]["source"])
    scores = pilot["evaluation"]["scores"]

    def wins(mode,stage):
        opponent = scores[mode][stage]["opponents"]["uniform"]
        return f"{opponent['wins']}/{opponent['n']}"

    turns = pass_counts(data["duel"])
    before,after = (turns["puct",who,-1] for who in ("initial","trained"))
    return (f"Against a bot that picks uniformly from legal moves, Qwen won {wins('puct','start')} "
            f"before Go training and {wins('puct','final')} afterward with search. Without search it won "
            f"{wins('direct','start')} before and {wins('direct','final')} afterward. In the separate "
            f"head-to-head games with search, White passed on {before[0]}/{before[1]} turns before training "
            f"and {after[0]}/{after[1]} afterward. Frequent passing is a clue. These games alone cannot "
            "establish why the trained player lost.")


def finding(c):
    """Never infer the truth of a sentence from the legality of its proposed move."""
    if c["move"] is None:
        return "The required two-line format was missing. No move scored."
    if not c["legal"]:
        return f"{c['move']} is illegal here."
    count = c["taken"]
    win = " It wins immediately." if c["wins_now"] else ""
    same = "matches" if c["same"] else "differs from"
    return (f"{c['move']} is legal and {same} the recorded move. "
            f"It captures {count} opposing stone{'s' if count!=1 else ''}."+win)


def ground_truth(state,index):
    """Distinguish a known terminal outcome from a local tactic with unknown eventual value."""
    if index<2:
        margin = verify_replay(state.size,(*state.moves,state.pass_move))*state.turn
        if margin<=0:
            raise ValueError("The second pass must win on this board")
        return (f"Only pass would end the game now and win by {margin:g}. A placement resets the "
                f"pass count. White gets {KOMI[state.size]} compensation points regardless of the move.")
    last = coordinate(state.size,state.moves[-1])
    target = action(state.size,"D3")
    after = state.play(target)
    count = state.white.bit_count()-after.white.bit_count()
    if state.turn!=1 or state.legal[state.moves[-1]] or not count:
        raise ValueError("The capture check expects a White stone on the preceding move")
    return (f"White just played {last}. Black cannot play on that occupied point. D3 captures {count} "
            "stone. We do not know the best continuation.")


def compact(raw):
    """Rebuild boards and the exact consequences of each proposed action for the explorer."""
    boards = []
    for i,b in enumerate(verify(raw)):
        s = b["state"]
        answers = {}
        for r in raw["rows"]:
            if r["case"]!=i:
                continue
            c = r["check"]
            move = action(s.size,c["move"]) if c["legal"] else None
            answers[r["stage"]] = {**r,"finding":finding(c),"move":move}
        color = "Black" if s.turn==1 else "White"
        boards.append({"label":LABELS[i],"board":list(s.rows),"played":b["played"],"side":color,
                       "active":b["active"],"ply":len(s.moves)+1,"actual":b["actual"],"answers":answers,"truth":ground_truth(s,i)})
    result = {"boards":boards}
    result["note"] = note(result)
    return result


def note(d):
    rows = [r for b in d["boards"] for r in b["answers"].values()]
    legal = sum(r["check"]["legal"] for r in rows)
    same = sum(r["check"]["same"] for r in rows)
    limit = sum(r["stop"]=="limit" for r in rows)
    n = len(rows)
    return (f"{legal}/{n} answers gave one legal move in the required format. "
            f"{same}/{n} matched the move played. {limit}/{n} reached the token limit. "
            "These selected examples measure neither playing strength nor the accuracy of the prose.")


def block(text):
    """Keep arbitrary response text inert, even if it contains a Markdown fence."""
    fence = "`" * max(3,1+max((len(s) for s in re.findall("`+",text)),default=0))
    return f"{fence}text\n{text}\n{fence}"


def examples(d,*,all_stages=False):
    """The short view always shows the adapter that actually played this board."""
    out = []
    for b in d["boards"]:
        out.append(f"#### {b['label']} · {b['side']} to play at move {b['ply']}")
        out.append(f"The Go player chose **{b['played']}** and finished with a margin of {b['actual']:+g} "
                   f"from its side. We asked the same decoder a new question.")
        out.append("**Referee check.** "+b["truth"])
        if all_stages:
            out.append(block(b["answers"][b["active"]]["prompt"]))
        for stage in STAGES if all_stages else (b["active"],):
            r = b["answers"][stage]
            out.append(f"**{STAGE[stage]}**"+(" · token limit reached" if r["stop"]=="limit" else ""))
            out.append(block(r["answer"]))
            out.append(r["finding"])
    return "\n\n".join(out)


def write(d,root):
    """Store every response together with the original question and the raw evidence link."""
    from .language_probe import FILE
    from .records import read_json
    from .reports import SITE, resources, save

    raw = read_json(FILE)
    path = root/NAME_TEXT
    save(path/"experiment.md",f"""# {TITLE}

{CAVEAT}

{note(d)}

[Selection and method](../../reviews/27-language-probe.md) · [Check of the individual claims](../../reviews/{NAME_TEXT}.md) · [Raw prompts, token IDs, export hashes and checks](../../../results/checks/language.json) · [Interactive boards]({SITE}#languageProbe) · [Replay](../../../docs/audit.md#language-probe)

We used the same user message at each stage per board. The chat template closes the empty thinking section. Greedy generation stops at the end marker or {raw['limit']} new tokens. We show the complete input once per board and every answer, even when it fails the format check. Every margin is the score in the original game.

{examples(d,all_stages=True)}

## Resources

The Base match also used the GPU during this probe. Elapsed time {raw['resources']['elapsed_s']:.1f} s. {resources({'resources':raw['resources'],'id':NAME_TEXT})}
""")
    save(path/"learnings.md",f"""# What does this check establish?

{note(d)}

{CAVEAT} The first two boards come from training games and may have entered a later update. The third board comes from a selected loss. Each answer is conditional on the supplied list of legal moves and the decoding rule. A separate experiment must put the reason before the action in actual self-play to test that interface. [Full record](experiment.md) · [Selection rule](../../reviews/27-language-probe.md).
""")


def manuscript(p,data):
    """Show the active adapters in the paper. All output tokens are retained in the evidence."""
    p.page("Appendix   /   Initialization and language")
    p.head("What did the starting player know?")
    p.p("The released Qwen language weights are already trained. The two new Go layers start with "
        "random weights and zero biases. Their scores can guide play before any Go update because "
        "the referee masks illegal actions. The same initialization is retained for comparison [20][24].")
    p.p(baseline(data)+" [20]")
    p.head(TITLE,13)
    if not (d:=data.get("language")):
        p.p(PENDING+" The chat task is separate from the original games. We will also test a player "
            "that generates a reason and a single move during search-guided reinforcement learning [18].")
        return
    p.p(CAVEAT+" "+note(d)+" [20]",9.2)
    for b in d["boards"]:
        r = b["answers"][b["active"]]
        p.head(f"{b['label']}   /   {b['side']} to play   /   {STAGE[b['active']]}",11)
        p.p(r["answer"],8.7,pad=10,literal=True)
        p.p(f"Original action {b['played']}. {r['finding']} {b['truth']}",8.7)
    p.p("These prompts include the legal actions. Both training positions may have entered a later "
        "update. All prompts, answers, stopping conditions and token IDs are in the study record [20].",9)
