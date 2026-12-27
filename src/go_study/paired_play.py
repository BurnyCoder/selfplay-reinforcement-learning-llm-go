"""Check one fixed input across checkpoints and keep pilot counterfactuals separate.

The schedule, not the result, selects the opening. See reports/reviews/12-paired-examples.md.
Only the post-trained development pilot receives the extra terminal-move analysis.
"""
from collections import Counter

from .analysis import SETTINGS
from .evaluation import stages
from .go import coordinate, replay
from .katago import Engine
from .registry import Job
from .root_visits import DEPTH
from .value_check import PILOT, first_win

ENDINGS = ("none","taken","delayed","draw","loss")


def replay_pilot(notes,g):
    """Keep the original outcome. End only when Qwen can secure a win with a second pass."""
    groups = notes.setdefault("passes",[])
    changes = notes.setdefault("changes",[])
    key = {k:g[k] for k in ("mode","checkpoint","opponent")}
    if not groups or any(groups[-1][k]!=v for k,v in key.items()):
        groups.append({**key,"counts":dict.fromkeys(ENDINGS,0)})
    opportunity = first_win(g,g["color"])
    outcome = opportunity[2] if opportunity else "none"
    groups[-1]["counts"][outcome] += 1
    if outcome in ("draw","loss"):
        ply,margin,_ = opportunity
        changes.append({**key,"opening_id":g["opening_id"],"color":g["color"],"ply":ply+1,
                        "pass_margin":margin,"outcome":outcome,"actual_points":g["points"]})


def note_behavior(notes,g):
    """Count passes with a choice, after the fixed opening. See reports/reviews/15-early-passes.md."""
    groups = notes.setdefault("behavior",[])
    key = {k:g[k] for k in ("mode","checkpoint","opponent")}
    if not groups or any(groups[-1][k]!=v for k,v in key.items()):
        colors = {k:dict.fromkeys(("choices","passes","early","early_passes"),0)
                  for k in ("black","white")}
        groups.append({**key,**colors,"games":0,"plies":0,"forced":0})
    row = groups[-1]
    row["games"] += 1
    row["plies"] += len(g["decisions"])
    counts = row["black" if g["color"]==1 else "white"]
    # audit_match already checked role, full legal set, moves and terminal state.
    continuation = g["moves"][len(g["opening"]):]
    for i,(move,d) in enumerate(zip(continuation,g["decisions"],strict=True)):
        if d["role"]!="player":
            continue
        if len(d["legal"])==1:
            row["forced"] += 1
            continue
        passed = int(move==g["size"]**2)
        counts["choices"] += 1
        counts["passes"] += passed
        if i<DEPTH:
            counts["early"] += 1
            counts["early_passes"] += passed


def check_behavior(notes,ev,pairs):
    """Respect the shorter first-block panel and both colors' available turns."""
    expected = [(m,c,b) for m,c in pairs for b in (SETTINGS[:2] if c=="first" else SETTINGS)]
    groups = notes["behavior"]
    if [(r["mode"],r["checkpoint"],r["opponent"]) for r in groups]!=expected:
        raise ValueError("Missing or repeated match group")
    for (mode,checkpoint,bot),r in zip(expected,groups,strict=True):
        games = ev["scores"][mode][checkpoint]["opponents"][bot]["n"]
        turns = r["forced"]+r["black"]["choices"]+r["white"]["choices"]
        # The learner can play at most one more or one fewer move than its opponent per game.
        if (r["games"]!=games or r["plies"]<2*games or abs(2*turns-r["plies"])>games
                or any(type(r[k]) is not int or r[k]<0 for k in ("games","plies","forced"))):
            raise ValueError("Invalid match duration or forced pass count")
        for d in (r["black"],r["white"]):
            if (any(type(v) is not int or v<0 for v in d.values())
                    or d["early"]>min(d["choices"],games//2*(DEPTH//2))
                    or d["early_passes"]>min(d["early"],d["passes"])
                    or d["passes"]-d["early_passes"]>d["choices"]-d["early"]):
                raise ValueError("Invalid match pass denominator")


def note_game(notes,g):
    """Consume one game after the independent match audit. Only the learner's first move is shown."""
    note_behavior(notes,g)
    if g["run_id"]==PILOT.run_id:
        replay_pilot(notes,g)
    if g["opponent"]!=SETTINGS[0] or g["opening_id"]!=0 or g["color"]!=1:
        return
    s = replay(g["size"],g["opening"])
    moves = notes.setdefault("moves",[])
    mode,name = g["mode"],g["checkpoint"]
    if (s.turn!=1 or g["decisions"][0]["role"]!="player" or
            any((d["mode"],d["checkpoint"])==(mode,name) for d in moves)):
        raise ValueError("Invalid or repeated first action")
    if notes.setdefault("opening",list(s.moves))!=list(s.moves):
        raise ValueError("Different opening in paired illustration")
    notes.update(prompt=s.prompt,board=list(s.rows))
    i = g["moves"][len(s.moves)]
    d = g["decisions"][0]
    moves.append({"mode":mode,"checkpoint":name,"move":i,"action":coordinate(s.size,i),
                  "probability":d["policy"][i],"visits":d["visits"][i] if mode=="puct" else None,
                  "value":d["value"],"actual_points":g["points"],"margin":g["margin"]})


def check(notes,config,ev,exports):
    """Check all settings, opening identities and public export digests before showing the examples."""
    job = Job(**config["job"])
    meta = ev["identity"]
    pairs = stages(job)
    weights = {c:exports.get(c) for _,c in pairs}
    if not all(weights.values()) or meta["weights"]!=weights:
        raise ValueError("Match weights differ from public exports")
    if meta["spec"]!=config or meta["settings"]!=SETTINGS or ev["run_id"]!=job.run_id:
        raise ValueError("Different match inputs")
    if not job.run_id.startswith("dev-scripted-") and all(
            meta["engine"]!=Engine("evaluation",config["size"],None,b).identity for b in ("cuda","eigen")):
        raise ValueError("Different evaluation engine")
    s = replay(config["size"],meta["openings"][0])
    if (notes["opening"]!=list(s.moves) or notes["prompt"]!=s.prompt or notes["board"]!=list(s.rows)
            or [(r["mode"],r["checkpoint"]) for r in notes["moves"]]!=pairs):
        raise ValueError("Unpaired opening or checkpoint")
    for d in notes["moves"]:
        visits = d["visits"]
        outcome = (1 if d["margin"]>0 else 0 if d["margin"]<0 else .5)
        if (d["move"] not in s.placements or coordinate(s.size,d["move"])!=d["action"]
                or not -1<=d["value"]<=1 or not 0<=d["probability"]<=1 or outcome!=d["actual_points"]
                or (d["mode"]=="puct" and (type(visits) is not int or not 1<=visits<=config["trials"]))
                or (d["mode"]=="direct" and visits is not None)):
            raise ValueError("Invalid first decision")
    check_behavior(notes,ev,pairs)
    if job==PILOT:
        check_endings(notes,ev,pairs)
    elif "passes" in notes or "changes" in notes:
        raise ValueError("Terminal intervention outside pilot")


def check_endings(notes,ev,pairs):
    """A later win adds nothing. Each actual draw or loss can change only once."""
    groups = notes["passes"]
    expected = [(m,c,b) for m,c in pairs for b in SETTINGS]
    if [(r["mode"],r["checkpoint"],r["opponent"]) for r in groups]!=expected:
        raise ValueError("Missing or repeated pilot match group")
    n = len(ev["identity"]["openings"])
    seen,counts = set(),Counter()
    for r in notes["changes"]:
        key = (r["mode"],r["checkpoint"],r["opponent"])
        index,side = r["opening_id"],r["color"]
        case = (*key,index,side)
        if (key not in expected or case in seen or not 0<=index<n or side not in (-1,1)
                or side*r["pass_margin"]<=0 or r["outcome"] not in ("loss","draw")
                or r["actual_points"]!=(.5 if r["outcome"]=="draw" else 0)
                or r["ply"]<=len(ev["identity"]["openings"][index]) or (-1)**(r["ply"]-1)!=side):
            raise ValueError("Invalid terminal replay")
        seen.add(case)
        counts[(*key,r["outcome"])] += 1
    for (m,c,b),r in zip(expected,groups,strict=True):
        t = r["counts"]
        actual = ev["scores"][m][c]["opponents"][b]
        if (set(t)!=set(ENDINGS) or sum(t.values())!=actual["n"]
                or any(type(v) is not int or v<0 for v in t.values())
                or t["taken"]+t["delayed"]>actual["wins"]
                or t["loss"]>actual["losses"] or t["draw"]>actual["draws"]
                or any(t[k]!=counts[m,c,b,k] for k in ("loss","draw"))):
            raise ValueError("Inconsistent terminal counts")


def verify(folder,record):
    """Replay the linked public matches on CPU. The dummy work path is never used for writes."""
    from .evidence import audit_evaluation
    from .phases import load_spec
    from .training import Workspace

    spec = load_spec(folder)
    notes = {}
    ev = audit_evaluation(spec,Workspace(folder,folder),notes)
    check(notes,record["config"],ev,record["reload"]["exports"])
    if ev!=record["evaluation"] or notes!=record["paired"]:
        raise ValueError("Published decisions or scores differ")
    return {"run_id":spec.job.run_id,"games":ev["executed"],"matches_sha256":ev["matches_sha256"],
            "examples":len(notes["moves"]),"primary":{m:p["primary"] for m,p in ev["gains"].items()}}
