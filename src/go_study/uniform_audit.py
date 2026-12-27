"""Replay the numerical pilot against genuine random legal play. No fitting or model calls.

Rules https://tromp.github.io/go.html . For the older value transform see DeepMind
https://github.com/google-deepmind/mctx/blob/6c8e6b744fd87d4b1f478cee37284da5ff17c698/mctx/_src/qtransforms.py#L49-L77
"""
from collections import Counter
from math import log1p, sqrt

import numpy as np

from .az_search import AlphaTree
from .evaluation import audit_match
from .go import coordinate, replay, verify_replay
from .records import read_json, read_lines, write_json
from .registry import DESIGN, LOCAL, RESULTS, digest
from .search import CFG, Node, Tree
from .value_check import PILOT

FILE = RESULTS/"checks"/"uniform-opponent.json"
RAW = "https://huggingface.co/datasets/"+DESIGN["hub"]+"/blob/main/runs/"+PILOT.run_id+"/matches.jsonl.zst"


def captures(s):
    """Count opponent stones removed by each legal placement. This does not evaluate the move."""
    enemy = int(s.turn==1)
    n = s.stones[enemy].bit_count()
    return {m:n-pair[enemy].bit_count() for m,pair in s.placements.items() if pair[enemy].bit_count()<n}


def observe(c,s,m,color):
    """Compare actual passes and the expectation of a single uniform draw on Qwen's own turn."""
    if len(s.placements)==1:
        c["forced_player" if s.turn==color else "forced_bot"] += 1
        return
    if s.turn!=color:
        c["bot"] += 1
        c["bot_passes"] += int(m==s.pass_move)
        return
    c["player"] += 1
    c["uniform_on_player"] += 1/len(s.placements)
    if m==s.pass_move:
        c["passes"] += 1
        c["behind"] += int(s.margin*color<0)
        c["capture"] += int(bool(captures(s)))
        c["ends_loss"] += int(s.moves[-1:]==(m,) and s.margin*color<0)


def compare_rules(s,d):
    """Keep the original priors and signed backups. Identify exactly where the ordering changes."""
    p = np.asarray(d["policy"],dtype=float)
    n = CFG["simulations"]
    if (s.moves[-1:]!=(s.pass_move,) or s.margin*s.turn>=0 or len(s.placements)<2
            or d["visits"][-1]!=n or d["q"][-1]!=-1 or d["evaluations"]!=1
            or not np.isclose(p.sum(),1.) or (p[s.legal]<=0).any() or p[~s.legal].any()):
        raise ValueError("Expected a known losing pass with no nonterminal leaf queries")
    # log of the saved policy is a valid set of logits, up to a shared constant.
    root = Node(s,np.log(p,where=s.legal,out=np.zeros_like(p)),d["value"])
    old = Tree(root,d["seed"],"puct",False,n)
    for i in range(n):
        if old.descend() is not None or not np.all(root.scaled()==0):
            raise ValueError("Prior alone does not explain the old traversal")
        if i==0:
            # One-variable intervention at traversal two. Same old parent count and bonus.
            t = 1+root.count
            c = CFG["pb_init"]+log1p((t+1)/CFG["pb_base"])
            bonus = c*sqrt(t)*root.prior/(1+root.visits)
            scores = root.q+bonus
            alt = int(scores.argmax())
            direction = int(root.actions[alt])
            change = {"old":int(root.actions[bonus.argmax()]),"next":direction,"scaled":float(root.scaled()[-1]),
                      "old_pass":float(bonus[-1]),"signed_pass":float(scores[-1]),"signed_other":float(scores[alt])}
    decision = old.decide()
    if (decision.move!=s.pass_move or decision.q.tolist()!=d["q"] or decision.visits.tolist()!=d["visits"]
            or change["old"]!=s.pass_move or direction==s.pass_move):
        raise ValueError("Saved visits or one-variable intervention disagree")
    # The current player's code also uses a different root count. Stop before any new leaf inference.
    signed = AlphaTree(root,d["seed"],False,n)
    if signed.descend() is not None:
        raise ValueError("Different first choice")
    second = signed.descend()
    if second is None or second[0].moves[-1]!=direction:
        raise ValueError("Unexpected second traversal")
    return dict(change,signed_next=int(second[0].moves[-1]),visits=n,prior=float(p[-1]),
                other_prior=float(p[direction]),last_bonus_ratio=float(p[-1]/n/p[direction]))


def game_counts(g):
    """Preserve move order and count both colors from the first move after the fixed opening."""
    side = g["color"]
    s = replay(g["size"],g["opening"])
    counts = Counter(games=1,wins=int(g["points"]==1),draws=int(g["points"]==.5),losses=int(g["points"]==0))
    for move in g["moves"][len(s.moves):]:
        observe(counts,s,move,side)
        s = s.play(move)
    if (not s.done or s.margin!=g["margin"] or (s.winner*side+1)/2!=g["points"]
            or s.margin!=verify_replay(g["size"],g["moves"])):
        raise ValueError("Incorrect uniform outcome")
    return counts


def summarize(rows,openings):
    """Require the same opening, color and bot stream on every before/after comparison."""
    from .registry import stable_seed

    index = 0
    table = []
    for mode in ("puct","direct"):
        for ckpt in ("start","final"):
            total = Counter()
            for i,h in enumerate(openings):
                for side in (1,-1):
                    g = rows[index]
                    index += 1
                    seed = stable_seed(DESIGN["evaluation"]["opponent_seed"],g["size"],h,"uniform",side)
                    if ((g["mode"],g["checkpoint"],g["opening_id"],g["color"],g["match_seed"])!=(mode,ckpt,i,side,seed)
                            or g["opening"]!=h or g["moves"][:len(h)]!=h):
                        raise ValueError("Incorrect opening assignment")
                    total.update(game_counts(g))
            table.append(dict(total,mode=mode,checkpoint=ckpt))
    if index!=len(rows):
        raise ValueError("Unexpected uniform game")
    return table


def result(raw,source):
    """A signed-out reader can reproduce the full check with the original compressed match file."""
    path = raw/"matches.jsonl.zst"
    sha = digest(path)
    if sha!=source["evaluation"]["matches_sha256"]:
        raise ValueError("Wrong pilot evaluation archive")
    rows = []
    losses = []
    for g in read_lines(path):
        if g["opponent"]!="uniform":
            continue
        audit_match(g,verify_opponents=True)
        rows.append({k:g[k] for k in ("size","color","opening","opening_id","mode","moves","points",
                                      "match_seed","margin","checkpoint")})
        if (g["mode"]=="puct" and g["checkpoint"]=="final" and g["points"]==0
                and g["decisions"][-1]["role"]=="player" and len(g["decisions"][-1]["legal"])>1):
            losses.append({"index":len(rows)-1,"last":g["decisions"][-1]})
    return {"source":PILOT.run_id,"sha256":sha,"games":rows,"losses":losses}


def view(r,source):
    """Rebuild the public illustration from the actual board and the two selection rules."""
    if r["source"]!=PILOT.run_id or r["sha256"]!=source["evaluation"]["matches_sha256"]:
        raise ValueError("Wrong pilot")
    table = summarize(r["games"],source["evaluation"]["identity"]["openings"])
    if table[1]["ends_loss"]!=1 or len(r["losses"])!=1:
        raise ValueError("Case is not the unique avoidable second pass ending in a searched loss")
    example, = r["losses"]
    g = r["games"][example["index"]]
    if g["mode"]!="puct" or g["checkpoint"]!="final" or g["color"]!=1 or game_counts(g)["ends_loss"]!=1:
        raise ValueError("Wrong terminal illustration")
    s = replay(g["size"],g["moves"][:-1])
    d = example["last"]
    check = compare_rules(s,d)
    choices = []
    for m,count in captures(s).items():
        after = s.play(m)
        if after.done or verify_replay(s.size,after.moves,require_terminal=False)!=after.margin:
            raise ValueError("Inconsistent nonterminal capture")
        choices.append({"action":coordinate(s.size,m),"captures":count,"margin":after.margin,
                        "move":m,"board":list(after.rows)})
    return {"table":table,"trial":dict(check,board=list(s.rows),move=s.pass_move,ply=len(g["moves"]),
             value=d["value"],margin=s.margin,alternative=coordinate(s.size,check["next"]),
             placements=len(s.placements)-1,choices=choices)}


def run(folder):
    """The first local replay writes a compact record. Verification compares all fields."""
    source = read_json(RESULTS/"runs"/(PILOT.run_id+".json"))
    data = result(folder or LOCAL/PILOT.run_id,source)
    report = view(data,source)
    if folder or FILE.exists():
        if read_json(FILE)!=data:
            raise ValueError("Changed random-opponent evidence")
    else:
        write_json(FILE,data)
    return report
