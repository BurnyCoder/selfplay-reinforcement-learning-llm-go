"""Verify the decisions repeated across the language run's interruption.

No GPU is queried here. The archived root vectors come from replaying each of
the two journal suffixes against the same committed prefix. See review 56.
"""
from hashlib import sha256

from .go import coordinate
from .records import encoded
from .registry import RESULTS
from .verbal import CFG, NAME

FILE = RESULTS/"checks"/"language-resume.json"
FOLLOWUP = RESULTS/"checks"/"language-replay.json"


def fingerprint(data):
    """Match the canonical serialization used by the local journal."""
    return sha256(encoded(data).encode("utf-8")).hexdigest()


def recovery(raw):
    """Compare until the first divergent move in each game, including that decision."""
    if raw["run"]!=NAME or not raw["prior"] or len(raw["prior"])!=len(raw["restored"]):
        raise ValueError("Unpaired restart")
    matched = actions = visits = text = 0
    divergent,seen = set(),set()
    for a,b in zip(raw["prior"],raw["restored"],strict=True):
        key = a["index"],a["ply"]
        if key in seen or key!=(b["index"],b["ply"]):
            raise ValueError("Wrong game or ply in recovery record")
        seen.add(key)
        for row in (a,b):
            n = row["visits"]
            if (len(n)!=CFG["size"]**2+1 or min(n)<0 or sum(n)!=CFG["trials"] or
                    not 0<=row["move"]<len(n) or not n[row["move"]]):
                raise ValueError("Invalid repeated search")
        if a["index"] not in divergent:
            matched += 1
            text += a["reason_sha256"]!=b["reason_sha256"]
            visits += a["visits"]!=b["visits"]
            if a["move"]!=b["move"]:
                actions += 1
                divergent.add(a["index"])
    return {"moves":len(seen),"matched":matched,"action_changes":actions,"visit_changes":visits,
            "text_changes":text}


def verify_retained(rows,games):
    """Check all rerun decisions against the games used in training, even after divergence."""
    records = {g["index"]:g for g in games}
    for ref in rows:
        g,i = records[ref["index"]],ref["ply"]-1
        decision = g["decisions"][i]
        if (g["moves"][i]!=ref["move"] or
                fingerprint(decision["text"]["tokens"])!=ref["reason_sha256"] or
                any(decision[k]!=ref[k] for k in ("visits","q","value","policy"))):
            raise ValueError("Retained decision differs from the restart evidence")


def verify_prefix(raw,games):
    """Bind the final game records to all decisions in the recovered batch."""
    verify_retained(raw["restored"],games)
    until = min(x["ply"] for x in raw["restored"])-1
    prefix = [(g["id"],g["moves"][:until],g["decisions"][:until]) for g in games]
    if fingerprint(prefix)!=raw["retained_sha256"]:
        raise ValueError("Historical language decisions changed during recovery")


def note(raw):
    """Report only comparable positions. A later move may be on a different board."""
    r = recovery(raw)
    return (f"After Windows restarted, the second block resumed with all {raw['updates']} updates and "
            f"{raw['covered']['decisions']} saved moves intact. Of {r['moves']} decisions replayed after "
            f"that save, {r['matched']} had identical histories. The generated text changed on "
            f"{r['text_changes']} of those positions, visits changed on {r['visit_changes']} and "
            f"the played move changed on {r['action_changes']}. Only the resumed games supply targets.")


def followup(raw):
    """Report the next interruption separately from the prior operating-system restart."""
    r = recovery(raw)
    return (f"A later worker resumed from {raw['covered']['decisions']} saved moves, with "
            f"{raw['updates']} updates intact. On {r['matched']} identical histories, "
            f"{r['text_changes']} answers, {r['visit_changes']} visit distributions and "
            f"{r['action_changes']} played moves changed.")


def detail(raw):
    """Describe the first differing selection in chronological order, without judging its quality."""
    a,b = next((x,y) for x,y in zip(raw["prior"],raw["restored"],strict=True) if x["move"]!=y["move"])
    first,second = (coordinate(CFG["size"],x["move"]) for x in (a,b))
    return (f"The last event was at {raw['last'][11:19]} UTC. The next worker restored the snapshot "
            f"at {raw['resumed'][11:19]} UTC. The compressed records and console agreed over "
            f"{raw['verified_events']:,} events when read in full. Game index {a['index']} at ply "
            f"{a['ply']} changed from {first} to {second}. Subsequent states of that game do not test "
            "repeatability on the same input. The operator reported an OS restart. Windows recorded "
            f"the next boot at {raw['restart']['boot_utc'][11:19]} UTC.")
