"""Separate learned vs starting players from both players vs uniform legal play."""
from .az_report import GIT, link
from .challenge_report import record
from .verbal import DIGIT_RUN, NAME, TERMINAL_RUN

FIELDS = ["Training condition","Updates","Vs start, search","Vs start, direct","Start vs bot","Trained vs bot"]
KEYS = ["label","updates","search","direct","start_uniform","uniform"]
DESCRIPTION = ("Each cell shows wins / draws / losses for the named player. “Start” means the same model before "
               "Go reinforcement learning. Each checkpoint pair swaps colors with equal search budgets. Direct "
               "play disables search on both sides. The bot chooses uniformly among legal moves including pass. "
               "Only Qwen searches in the bot columns. Training volumes and openings differ between rows.")


def rows(data):
    """Use one row per match panel. Never pool repeat games with the qualifying result."""
    out = []
    for key,run,title in (("az",NAME,"English, token probabilities"),
                          ("terminal",TERMINAL_RUN,"English, proven pass targets"),
                          ("numbers",DIGIT_RUN,"English, written scores")):
        if key=="terminal" and not data.get(key) and not data.get("terminal_status"):
            continue
        r = data.get(key) or {}
        panels = r.get("evaluation",{}).get("panels",{})
        first = data.get(key+"_first")
        updates = r["training"]["updates"] if r else (
            f"{first['training']['updates']} so far" if first else "Pending")
        def result(name,panels=panels):
            return record(panels[name]["scores"]) if name in panels else "Pending"
        out.append({"label":title,"updates":updates,"search":result("primary"),"direct":"—",
                    "start_uniform":result("uniform-start"),"uniform":result("uniform-final"),"url":link(run)})
        if "repeat" in panels:
            out.append({"label":title+" (repeat)","updates":updates,"search":result("repeat"),"direct":"—",
                        "start_uniform":"—","uniform":"—","url":link(run)})
    if not data.get("duel"):
        return out
    # Link controls only to an identical trained export. A first-block checkpoint is not final.
    runs = {r["id"]:r for r in data["runs"]}
    for match in [data["duel"],*data.get("challenges",[])]:
        source = runs[match["source"]]
        pilot = match is data["duel"]
        folder = "head-to-head" if pilot else match["id"]
        label = "Post-trained, Go heads" if pilot else match["label"]
        bot = ("—","—")
        if (pilot or (match["checkpoint"]=="final" and not match["repeat"])) and source.get("evaluation"):
            scores = source["evaluation"]["scores"]["puct"]
            bot = tuple(record(scores[k]["opponents"]["uniform"]) for k in ("start","final"))
        out.append({"label":label,"updates":match.get("updates",source["updates"]),"search":record(match["scores"]["puct"]),
                    "direct":record(match["scores"]["direct"]),"start_uniform":bot[0],"uniform":bot[1],
                    "url":f"{GIT}/blob/main/reports/experiments/{folder}/experiment.md"})
    return out


def markdown(table):
    """A missing comparison is a dash. An outstanding primary measurement is marked pending."""
    lines = ["| "+" | ".join(FIELDS)+" |","|---|---:|---:|---:|---:|---:|"]
    for row in table:
        cols = [f"[{row['label']}]({row['url']})",*(str(row[k]) for k in KEYS[1:])]
        lines.append("| "+" | ".join(cols)+" |")
    return "\n".join(lines)+"\n\n"+DESCRIPTION+" A dash means no separate score in this row."
