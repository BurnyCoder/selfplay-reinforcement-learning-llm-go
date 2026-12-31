"""Summarize repeated actor calls from the archived replay for the development report."""
from .registry import DESIGN


def note(d):
    """Keep distinct denominators for prompt-level and batch-size-matched comparisons."""
    def total(key):
        return sum(b.get(key,0) for b in d["blocks"])

    return (f"In the first {len(d['blocks'])} pilot blocks, {total('changed'):,} of {total('repeat'):,} "
            f"repeat predictions differed from the first reading of the same prompt under fixed weights. "
            f"In {total('disjoint'):,} cases the top moves did not overlap after applying the later legal mask to both. "
            f"Comparing each prompt with its first reading at the same batch size gave "
            f"{total('same_changed'):,} differences in {total('same_size'):,} repeats. "
            "These are network scores inside search. The actual player samples from visit counts.")


def report(d):
    """Generate each table directly from the CPU verifier's output."""
    url = f"https://huggingface.co/datasets/{DESIGN['hub']}/tree/main/runs/{d['run_id']}"
    lines = ["## Observations", "", note(d),"",
             f"[Actor trace and pilot files]({url}) · [Computed counts](../../results/checks/pilot-batches.json)",
             "", ("| Block | Calls | Inputs | Repeats | Changed | Different best sets | Disjoint | "
                  "Repeated at same size | Changed at same size | Exact whole calls repeated |"),
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in d["blocks"]:
        fields = ("block","calls","inputs","repeat","changed","top_changed","disjoint",
                  "same_size","same_changed","whole_repeats")
        lines.append("| "+" | ".join(f"{b.get(k,0):,}" for k in fields)+" |")
    lines.extend(["","| Block | Largest absolute logit difference | Largest absolute value difference |",
                  "|---:|---:|---:|"])
    for b in d["blocks"]:
        lines.append(f"| {b['block']} | {b.get('logit_max',0):.6f} | {b.get('value_max',0):.6f} |")
    lines.extend(["","## How long did calls take?","",
                  "| Boards in later call | Adjacent prediction records | Median gap (ms) |",
                  "|---:|---:|---:|"])
    for row in d["timing"]:
        lines.append(f"| {row['n']} | {row['count']:,} | {row['median_ms']:g} |")
    return "\n".join(lines)
