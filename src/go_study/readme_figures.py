"""Shareable development results drawn from the existing match and language records.

Reuse the paper's board and typography. Each colored cell is a recorded game,
in opening order, with the trained player taking the indicated color.
"""
from .registry import DESIGN
from .verbal import CFG
from .visuals import CREAM, GREEN, INK, MINT, MUTED, OCHRE, PAPER, RUST, Sheet, board

MARKS = {1: ("W", GREEN), 0.5: ("D", MUTED), 0: ("L", RUST)}


def paired(match):
    """Align the same opening across colors and reconcile each cell with the score table."""
    games = [g for g in match["games"] if g["mode"] == "puct"]
    outcomes = {(g["opening_id"], g["color"]):g["points"] for g in games}
    scores = match["scores"]["puct"]
    ids = range(len(match["openings"]))
    if len(outcomes) != len(games) or len(games) != 2*len(ids) or scores["games"] != len(games):
        raise ValueError("Incomplete color pairs")
    for value, key in zip(MARKS, ("wins", "draws", "losses"), strict=True):
        if sum(x == value for x in outcomes.values()) != scores[key]:
            raise ValueError("Archived score and paired games disagree")
    return [[outcomes[i, side] for i in ids] for side in (1, -1)]


def score_row(s, y, label, match, run):
    """Match totals have text labels so that no result depends on color alone."""
    s.label(62, y+39, label, 33, INK, True, 320)
    s.label(62, y+79, f"{run['updates']:,} updates", 23, MUTED)
    for j, points in enumerate(paired(match)):
        top = y+51*j
        s.label(408, top+29, ("Black", "White")[j], 22, MUTED, True)
        stride = 670/len(points)
        for i, point in enumerate(points):
            letter, color = MARKS[point]
            x = 502+i*stride
            s.rect(x, top, stride-5, 41, color, 6)
            s.label(x+(stride-5)/2, top+29, letter, 22, PAPER, True, stride-8, True)
    record = match["scores"]["puct"]
    s.label(1288, y+59, f"{record['wins']} / {record['draws']} / {record['losses']}", 30, INK, True, 183, True)


def overview(s, data, matches):
    """The earlier Go-head panels cannot answer the question for the language player."""
    trial = matches[0]
    s.rect(0, 0, s.width, 226, INK)
    s.label(60, 53, "HYPERCURIOUS LAB     /     QWEN  ×  GO", 21, MINT, True)
    s.label(1218, 53, data["as_of"][:10], 20, CREAM, True)
    s.label(57, 134, "Does self-play make Qwen stronger at Go?", 57, CREAM, True, 1320)
    s.label(61, 190, "Both earlier players lost to their own starting checkpoints.", 33, OCHRE, True, 1316)
    s.label(61, 275, f"Matched {trial['size']}×{trial['size']} games   /   "
            f"{trial['trials']} search simulations per move on each side   /   colors swapped", 27, INK, True, 1320)
    s.label(61, 334, "TRAINED PLAYER", 20, GREEN, True)
    s.label(408, 334, "COLOR", 19, GREEN, True)
    s.label(502, 334, "ONE COLUMN PER OPENING WITHIN EACH MATCH", 19, GREEN, True, 661)
    s.label(1288, 334, "W / D / L", 21, GREEN, True, center=True)
    by_id = {r["id"]:r for r in data["runs"]}
    for y, title, match in zip((359, 480), ("Post-trained Qwen", "Base Qwen"), matches, strict=True):
        score_row(s, y, title, match, by_id[match["source"]])
    s.label(61, 622, "W = win, D = draw, L = loss for the trained player. The two matches used different openings.",
            24, MUTED, width=1316)
    s.rect(0, 660, s.width, 150, "#dcefe5")
    s.label(61, 708, "PRIMARY EXPERIMENT    /    ENGLISH BEFORE SEARCH", 22, GREEN, True)
    label = "See separate match" if data.get("az", {}).get("evaluation") else "Match pending"
    s.label(1254, 708, label, 22, GREEN, True, 245, True)
    s.label(61, 761, "Qwen explains the board", 27, INK, True, 354)
    s.arrow(438, 752, 506)
    s.label(534, 761, "Tokens score moves and outcome", 27, INK, True, 478)
    s.arrow(1031, 752, 1093)
    s.label(1117, 761, "Search picks a move", 27, INK, True, 259)


def evidence(s, data):
    """Use only rule-checkable pass outcomes for the three illustrative positions."""
    first = data["az_first"]
    cases = data["late_passes"]["cases"]
    s.label(60, 882, "What happened after a pass?", 43, INK, True)
    s.label(60, 932, "Self-play supplies the search visits and final result. AdamW adjusts small LoRA adapters.",
            27, INK, width=1316)
    block = first["observed"]["blocks"][0]
    s.label(60, 975, f"First block    /    {block['games']} games    /    {block['positions']} positions    /    "
            f"{first['tree_replay']['1']['simulations']:,} simulations    /    "
            f"{first['training']['updates']} updates", 24, MUTED, width=1316)
    s.label(60, 1018, "Each opponent just passed. Another pass ends the game, so its score is exact.",
            25, GREEN, True, 1316)
    for i, case in enumerate(cases):
        x = 60+449*i
        board(s, x, 1054, 407, case)
        avoided = case["margin"] < 0 and case["move"] != CFG["size"]**2
        caption = "Avoided immediate loss" if avoided else case["status"]
        s.label(x, 1517, caption, 28, GREEN if avoided else RUST, True, 415)
        action = "passed" if case["action"] == "pass" else f"played {case['action']}"
        s.label(x, 1560, f"{case['actor']} {action} on turn {case['ply']}", 24, INK, True, 416)
        s.label(x, 1600, f"Pass margin for mover   {case['margin']:+d}", 24, INK, width=415)
        s.label(x, 1640, f"Visits to pass   {case['passed']['visits']} / {data['late_passes']['trials']}",
                24, MUTED, width=415)
    s.label(60, 1702, f"Selected self-play positions after {data['late_passes']['updates']} updates. "
            "Rings mark placements. A pass places no stone.", 24, MUTED, width=1316)
    s.rect(0, 1743, s.width, 300, INK)
    status = ("The language player has no head-to-head result yet." if not data.get("az", {}).get("evaluation")
              else "See the separate language match record in the paper.")
    s.label(60, 1811, status, 34, MINT, True, 1310)
    s.label(60, 1861, "The test requires a majority against the starting player, then another on fresh openings.",
            25, CREAM, width=1310)
    s.label(60, 1902, "These examples illustrate decisions. They cannot establish an effect across training seeds.",
            25, CREAM, width=1310)
    s.line(60, 1940, 1375, 1940, "#729992")
    s.label(60, 1996, "Libor “Burny” Burian    /    Hypercurious Lab", 22, CREAM, True)
    s.label(650, 1996, "github.com/"+DESIGN["github"], 21, MINT, width=728)


def draw(data, folder):
    """Draw the original paired pilot comparisons only. Later candidates keep their own results."""
    base = next((r for r in data.get("challenges", []) if r["key"] == "base"), None)
    if not (base and data.get("duel") and data.get("az_first") and data.get("late_passes")):
        return
    matches = data["duel"], base
    for m in matches:
        counts = m["scores"]["puct"]
        if counts["wins"] >= counts["losses"] or m["trials"] != CFG["trials"] or m["size"] != CFG["size"]:
            raise ValueError("Review the pilot caption and budgets before publishing")
    for poster in (False, True):
        s = Sheet(1440, 2040 if poster else 810)
        overview(s, data, matches)
        if poster:
            evidence(s, data)
        s.raster(1.5 if poster else 1).save(folder/("results-poster.png" if poster else "results-card.png"))
