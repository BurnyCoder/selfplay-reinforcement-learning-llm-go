"""Reproduce the observed input shape that motivated training long positions separately."""
from statistics import median

from .registry import RESULTS
from .verbal import CFG, NAME

FILE = RESULTS/"checks"/"language-accumulation.json"


def summary(record):
    """Report hypothetical padded work as token slots. This is not a measured VRAM saving."""
    rows = record["lengths"]
    snapshot = record["selfplay"]
    if (record["run"]!=NAME or record["updates"]!=0 or record["block"]!=1 or
            record["micro"]!=CFG["micro"] or record["forks"]!=2 or len(rows)!=snapshot["decisions"]
            or len({(x["game"],x["turn"]) for x in rows})!=len(rows)
            or snapshot["simulations"]!=len(rows)*CFG["trials"] or
            any(r["input"]+r["answer"]+record["suffix"]!=r["width"] for r in rows)):
        raise ValueError("Inconsistent input widths or snapshot")
    longest = max(rows,key=lambda x:x["width"])
    single = record["forks"]*longest["width"]
    return (f"At {record['at'][11:19]} UTC, {len(rows):,} played positions had a median explanation of "
            f"{median(r['answer'] for r in rows):g} tokens excluding the end marker. The longest complete input "
            f"had {longest['input']:,} prompt tokens, {longest['answer']:,} generated tokens and a cue of "
            f"{record['suffix']} tokens. If selected alongside a shorter answer, the two positions and their "
            f"two continuations would require {single*record['micro']:,} padded token slots at once. "
            f"Processing the long position separately requires {single:,} for it. No explanation is shortened. "
            "These are input shapes, not measured GPU memory.")
