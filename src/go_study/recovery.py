"""Reconstruct the interrupted pilot block, retaining an independent record of both attempts.

This is a post hoc engineering check. Only the resumed trajectory feeds the next actor.
The journal and optimizer stay local. Compute on the same board IDs in both traces.
"""
import json
from datetime import datetime
from itertools import batched, islice

import numpy as np

from .audit import BATCH, FIELDS, LOSSES, compare, examples
from .records import read_json, read_lines, write_json, write_lines
from .registry import DESIGN, LOCAL, RESULTS, digest

SUMMARY = RESULTS/"checks"/"pilot-recovery.json"
DISCARDED = "discarded-updates.jsonl.zst"
MEASURES = (*LOSSES, "grad_norm")
GAPS = ("logit", "value", *MEASURES)


def differences(rows, first, second):
    """Audit the CE and MSE of each attempt first, then compare predictions in absolute units."""
    for attempt in (first, second):
        compare(attempt, rows, attempt["metrics"])
    legal = np.asarray([r["legal"] for r in rows])
    logits = [np.asarray(t["logits"]) for t in (first, second)]
    values = [np.asarray(t["values"]) for t in (first, second)]
    # Only legal logits can change the greedy decision. Report the full logit vector gap as well.
    choices = [np.argmax(np.where(legal, a, -np.inf), axis=1) for a in logits]
    gap = {k: abs(first["metrics"][k]-second["metrics"][k]) for k in MEASURES}
    return {"step": first["step"], "changed_moves": int(np.count_nonzero(choices[0]!=choices[1])),
            "logit": float(np.max(np.abs(logits[0]-logits[1]))),
            "value": float(np.max(np.abs(values[0]-values[1]))), **gap}


def summarize(rows, original, retained, offset, batch=BATCH):
    """Compare every paired step, failing on any omitted, duplicated or misaligned example."""
    steps = []
    for i, (part, a, b) in enumerate(zip(batched(rows, batch), original, retained, strict=True), offset+1):
        if len(part)!=batch or a["step"]!=i or b["step"]!=i:
            raise ValueError("Unmatched update in recovery replay")
        steps.append(differences(part, a, b))
    return {"examples":len(rows), "steps":steps, **aggregate(steps)}


def aggregate(steps):
    """Use actual paired absolute gaps. An update here compares only the recorded fields."""
    return {"updates": len(steps),
            "changed_moves": sum(s["changed_moves"] for s in steps),
            "identical_outputs": sum(s["logit"]==s["value"]==0 for s in steps),
            "identical_updates": sum(all(s[k]==0 for k in GAPS) for s in steps),
            "peak": {k: max(s[k] for s in steps) for k in GAPS}}


def segment(path, block, interrupted):
    """Read just the training events up to the error or the next committed block."""
    events, pending, updates = {}, [], []
    with path.open("rb") as stream:
        for line in stream:
            if b'"event":"prediction"' in line[:112] or b'"event":"move"' in line[:112]:
                continue
            r = json.loads(line)
            event = r["event"]
            if event=="starting":
                events["start"] = r
            if (event=="resumed" or (event=="checkpoint" and r["phase"]=="learn")) and r["block"]==block:
                events["cursor"] = r
            if "cursor" not in events:
                continue
            if event=="train_batch":
                pending.append(r)
            if event=="update":
                # All released arrays and IDs are independently checked against the selected boards.
                if r["block"]!=block or not pending:
                    raise ValueError("Missing or unrelated training batch")
                updates.append({"step":r["step"],"metrics":{k:r[k] for k in MEASURES},
                                **{k:[x for part in pending for x in part[k]] for k in FIELDS}})
                pending = []
            if event==("error" if interrupted else "block"):
                events["end"] = r
                break
    if pending or "end" not in events or (not interrupted and events["end"]["block"]!=block):
        raise ValueError("Incomplete attempt")
    return events, updates


def elapsed(a, b):
    """Wall time between stamped events, separate from the retained optimizer's block timing."""
    diff = (datetime.fromisoformat(b["at"])-datetime.fromisoformat(a["at"])).total_seconds()
    if diff<0:
        raise ValueError("Unexpected event order")
    return diff


def capture(original, resumed):
    """Preserve the two observed pilot attempts without copying private paths or machine logs."""
    first, a = segment(original, 2, True)
    second, b = segment(resumed, 2, False)
    start, restart = first["start"], second["start"]
    cur, after = first["cursor"], second["cursor"]
    folder = LOCAL/start["run_id"]
    cfg = read_json(folder/"config.json")
    if (start["run_id"]!="dev-pilot-post-A-02" or start["settings"]!=cfg or restart["settings"]!=cfg
            or restart["run_id"]!=start["run_id"] or cur["updates"]!=after["updates"]
            or after["phase"]!="learn" or cur["sequence"]!=after["previous_sequence"]+1):
        raise ValueError("Evidence does not match the saved pilot cursor")
    stderr = original.with_suffix(".err").read_text(encoding="utf-8")
    if "ios_base::badbit" not in stderr or "[WinError 32]" not in first["end"]["message"]:
        raise ValueError("Unexpected failure record")
    block = read_json(folder/"timing-02.json")
    rows = examples(folder, 2, block)
    paired = summarize(rows, a, b, cur["updates"])
    write_lines(folder/DISCARDED, a)
    result = {"run_id": start["run_id"], "block": 2, "resume_step": cur["updates"],
              "error": "torch.save stream error, Windows sharing violation during cleanup",
              "initial_revision": start["revision"], "resume_revision": restart["revision"],
              "started": start["at"], "saved": cur["at"], "failed": first["end"]["at"],
              "restarted": restart["at"], "restored": after["at"], "committed": second["end"]["at"],
              "first_process_seconds": elapsed(start,first["end"]),
              "discarded_seconds": elapsed(cur,first["end"]),
              "gap_seconds": elapsed(first["end"],restart), "reload_seconds": elapsed(restart,after),
              "repeat_seconds": elapsed(after,second["end"]),
              "sha256": digest(folder/DISCARDED), "selection_sha256": block["selection_sha256"],
              "raw_sha256": block["raw_sha256"], **paired}
    write_json(SUMMARY, result)
    return result


def verify(folder):
    """Recreate all paired estimates from the two reduced traces in the public dataset."""
    data = read_json(SUMMARY)
    training = read_json(folder/"training.json")
    block = training["blocks"][data["block"]-1]
    if (training["run_id"]!=data["run_id"] or digest(folder/DISCARDED)!=data["sha256"]
            or any(block[k]!=data[k] for k in ("raw_sha256","selection_sha256"))):
        raise ValueError("Pilot sources changed")
    start = data["resume_step"]
    stop = start+data["updates"]
    replay = islice(read_lines(folder/"updates.jsonl.zst"),start,stop)
    retained = ({**r,"metrics":m} for r,m in zip(replay,training["metrics"][start:stop],strict=True))
    paired = summarize(examples(folder,data["block"],block),read_lines(folder/DISCARDED),retained,start)
    if any(v!=data[k] for k,v in paired.items()):
        raise ValueError("Recovered updates differ from archived measurements")
    return paired


def check(data, batch=BATCH):
    """Refuse inconsistent steps, counts or nonfinite observations in the compact evidence."""
    cursor = data["resume_step"]
    steps = data["steps"]
    if (not steps or len(steps)*batch!=data["examples"] or
            any(s["step"]!=i or not 0<=s["changed_moves"]<=batch or
                any(s[k]<0 or not np.isfinite(s[k]) for k in GAPS)
                for i,s in enumerate(steps, cursor+1)) or
            any(data[k]!=v for k,v in aggregate(steps).items())):
        raise ValueError("Invalid recovery summary")


def note(data):
    """Keep the repeated step out of playing-strength comparisons."""
    return (f"A checkpoint write failed in block {data['block']} of {data['run_id']}. "
            f"We repeated {data['updates']} updates on the same positions in the same order. "
            f"The highest-scoring legal move differed on {data['changed_moves']:,} of "
            f"{data['examples']:,} positions ({100*data['changed_moves']/data['examples']:.3f}%). "
            "Only the resumed updates feed the next player. This measures sensitivity during training.")


def plot(data):
    """Show the recorded step numbers and the change in legally available decisions."""
    from .diagnostics import panel
    from .visuals import CREAM, GREEN, INK, MINT, PAPER, RUST, Sheet

    s = Sheet(1440,535,CREAM)
    s.rect(0,0,1440,118,INK)
    s.label(48,49,"DEVELOPMENT   /   CHECKPOINT RECOVERY",20,MINT,True)
    s.label(48,93,"How closely did the repeated updates agree?",34,PAPER,True,1100)
    s.label(1230,76,f"Block {data['block']}",26,PAPER,True,160)
    metrics = {"metrics":data["steps"]}
    panel(s,45,143,metrics,"logit","Largest absolute logit difference","logits",GREEN,data["resume_step"]+1)
    panel(s,737,143,metrics,"changed_moves","Different top legal moves","positions",RUST,data["resume_step"]+1)
    s.label(48,484,f"{data['run_id']}   /   both attempts used the same boards, labels and order.",22,INK,True,1340)
    s.label(48,514,"The logit comparison includes every move score. The top-move comparison masks illegal moves.",
            20,INK,width=1340)
    return s.raster()


def report(data, history):
    """Build the public timeline and comparison table from recorded events and the independent replay."""
    audit = read_json(RESULTS/"checks"/"pilot-recovery-archive.json")
    retained = audit["replayed"]
    if (audit["run_id"]!=data["run_id"] or retained["steps"]!=data["steps"][-1]["step"]
            or audit["discarded_sha256"]!=data["sha256"] or audit["changed_moves"]!=data["changed_moves"]
            or audit["selection_sha256"]!=data["selection_sha256"]):
        raise ValueError("The journal replay does not match the two process transcripts")
    base = "https://github.com/"+DESIGN["github"]
    first, last = data["steps"][0], data["steps"][-1]
    lines = ["## Comparison of both attempts", note(data),
             ("[Paired data](../../results/checks/pilot-recovery.json) · "
             "[Independent journal replay](../../results/checks/pilot-recovery-archive.json) · "
             f"[Source comparison]({base}/compare/{data['initial_revision']}...{data['resume_revision']})"),
             "![Differences in raw scores and legal choices by update](../../docs/assets/recovery.png)"]
    rows = ["| Absolute difference | First batch | Largest across batches | Last batch |",
            "|---|---:|---:|---:|"]
    for label, key in [("Logit","logit"),("Value prediction","value"),("Cross-entropy","policy"),
                       ("Outcome MSE","value_mse"),("Summed loss","loss"),("Gradient norm","grad_norm")]:
        rows.append(f"| {label} | {first[key]:.6g} | {data['peak'][key]:.6g} | {last[key]:.6g} |")
    lines.extend(["\n".join(rows),
                  (f"Both attempts started from the save after update {data['resume_step']}. "
                  f"All predictions were identical on {data['identical_outputs']} of the {data['updates']} batches. "
                  "The prediction rows show the largest absolute gap within each batch. The remaining rows "
                  "compare batch summaries before taking an optimizer step. We reconstructed "
                  f"{retained['steps']} retained updates on {retained['examples']:,} positions with a "
                  f"maximum absolute loss discrepancy of {max(retained['maximum_error'].values()):.3g}.")])
    timeline = ["| Event | UTC |","|---|---|"]
    for key in ("started","saved","failed","restarted","restored","committed"):
        timeline.append(f"| {key.title()} | {data[key]} |")
    overhead = data["discarded_seconds"]+data["gap_seconds"]+data["reload_seconds"]
    lines.extend(["## What the restart cost", "\n".join(timeline),
                  (f"From successful save to failed attempt took {data['discarded_seconds']:.3f} s. "
                  f"The gap before starting again was {data['gap_seconds']:.3f} s and restoring took "
                  f"{data['reload_seconds']:.3f} s. These intervals add {overhead:.3f} s outside the retained "
                  f"trajectory. The next {data['repeat_seconds']:.3f} s, through the new block event, "
                  "cover the repeated optimization and save. Count this interval once. "
                  "The event boundaries can differ slightly from synchronized block timings.")])
    earlier = [r for r in history if r["id"]==data["run_id"] and data["started"]<=r["at"]<data["failed"]]
    if earlier and "gpu_wh" in earlier[-1]["resources"]:
        observation = earlier[-1]
        lines.append(f"The last archived pre-failure sample at {observation['at']} measured "
                     f"{observation['resources']['gpu_wh']:.4f} Wh of cumulative whole-GPU energy. "
                     "It omits the remainder of that process. The meter starts again after a restart. "
                     "The last worker's estimate alone understates total energy. "
                     "[Archived readings](../../results/progress.json).")
    return "\n\n".join(lines)
