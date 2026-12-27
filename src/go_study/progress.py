"""Export selected counts and device measurements without revealing game outcomes.

The timing rule in reports/preregistration.md uses only complete groups. These
observations never enter the choice of board, training volume, or study metric.
"""
import math
import re
from datetime import datetime

from .records import read_json, write_json
from .registry import DESIGN, LOGS, RESULTS, jobs

HISTORY = RESULTS/"progress.json"
HARDWARE = ("elapsed_s","cpu_percent","ram_gib","rss_gib","gpu_percent","vram_mib","gpu_w","gpu_wh")


def pace(live,finished,total):
    """Project only future self-play. Teacher timings and previous processes are different samples.

    Elapsed time in the active block uses two UTC observations from this same journal.
    https://docs.python.org/3.12/library/datetime.html#datetime.datetime.fromisoformat
    """
    rows = [r for r in live.get("blocks",[]) if r.get("source")=="pure"]
    if not rows or rows[-1]["block"]!=finished or finished>=total:
        return None
    durations = [r["seconds"] for r in rows]
    if any(not math.isfinite(t) or t<=0 for t in durations):
        return None
    mean = sum(durations)/len(rows)
    age = (datetime.fromisoformat(live["at"])-datetime.fromisoformat(rows[-1]["at"])).total_seconds()
    # Do not silently credit a long current block against blocks that have yet to start.
    if not 0<=age<mean:
        return None
    return {"sample":len(rows),"mean_seconds":mean,"remaining_seconds":mean*(total-finished)-age}


def snapshot(live):
    """Allowlist individual fields. In particular never publish partial scores or journal errors."""
    start = live["starting"]
    cfg,phase = start["settings"],start["phase"]
    job = cfg["job"]
    rid = job["run_id"]
    suffix = "-evaluation" if phase=="evaluation" else ""
    if (phase not in ("evaluation","training") or not re.fullmatch(r"[a-zA-Z0-9-]+",rid)
            or rid+suffix!=live["run_id"] or job["start"] not in ("post","base","random")):
        raise ValueError("Unexpected journal identity")
    move, saved = live.get("move",{}),live.get("checkpoint",{})
    finished = max(live.get("block",{}).get("block",0),saved.get("block",1)-1,
                   live.get("resumed",{}).get("block",1)-1)
    block = min(cfg["blocks"],finished+1)
    collected = live.get("collected",{})
    matches = live.get("matches",{})
    resources = live["resources"]
    # psutil.readthedocs.io/stable and docs.nvidia.com/deploy/nvml-api/latest
    # describe whole-device and host readings, which include unrelated workloads.
    metrics = {k:resources[k] for k in HARDWARE if k in resources}
    metrics["peak_mib"] = resources.get("peaks",{}).get("vram_mib")
    updates = max(live.get("update",{}).get("step",0),saved.get("updates",0),
                  live.get("resumed",{}).get("updates",0))
    state = ("paused" if "paused" in live else "stopped with error" if "error" in live
             else "finished" if "verified" in live
             or (phase=="evaluation" and "complete" in live) else "verifying" if "complete" in live
             else "in progress")
    mode = move.get("mode")
    extra = {}
    if phase=="evaluation":
        # A move can carry full model inputs. Export only recognized schedule labels.
        if move.get("checkpoint") in ("start","first","final"):
            extra["checkpoint"] = move["checkpoint"]
        if move.get("opponent") in [*DESIGN["evaluation"]["settings"],"start"]:
            extra["opponent"] = move["opponent"]
        if job.get("output")=="language" and (panel:=live.get("comparison")):
            # One journal contains several independent panels. Earlier scores stay out of public progress.
            from .az_match import ORDER

            key = panel["name"]
            if key not in ORDER:
                raise ValueError("Unknown language comparison")
            uniform = key.startswith("uniform-")
            extra.update(comparison=key,checkpoint="start" if key=="uniform-start" else "final",
                         opponent="uniform" if uniform else "start")
            mode = "alphazero"
            if matches.get("sequence",0)<panel["sequence"]:
                matches = {"completed":0,"scheduled":panel["games"]}
    if phase=="training" and cfg["volume"]:
        batch = DESIGN["training"]["batch"]
        planned = cfg["volume"]*cfg["blocks"]
        variable = job.get("output")=="language"
        if cfg["volume"]%batch or updates<0 or (not variable and updates*batch>planned):
            raise ValueError("Update count or block volume outside the training budget")
        extra = {"examples":updates*batch}
        if variable:
            extra["minimum"] = cfg["volume"]
        else:
            extra.update(target_updates=planned//batch,target_examples=planned)
        if state=="in progress":
            extra["pace"] = pace(live,finished,cfg["blocks"])
            # Self-play advances all active games by one ply. Completed batches have a newer collection event.
            active,width,ply = move.get("active"),cfg.get("parallel"),move.get("ply")
            if (move.get("block")==block and move.get("sequence",0)>collected.get("sequence",0)
                    and all(type(x) is int and x>0 for x in (active,width,ply)) and active<=width):
                extra.update(active=active,width=width,ply=ply)
    return {"at":live["at"],"id":rid,"phase":phase,"state":state,**extra,
            "model":job["start"],"size":cfg["size"],"trials":cfg["trials"],"volume":cfg["volume"],
            "finished":finished,"block":block,"blocks":cfg["blocks"],"updates":updates,
            "positions":collected["positions"] if collected.get("block")==block else 0,
            "mode":mode if mode in ("puct","direct","alphazero") else None,"completed":matches.get("completed",0),
            "scheduled":matches.get("scheduled"),"resources":metrics}


def capture(source=LOGS/"live.json",path=HISTORY):
    """A repeat read of a single event never adds another observation."""
    from .az_progress import attach

    live = read_json(source)
    row = snapshot(live)
    attach(row,live["starting"]["settings"])
    items = read_json(path) if path.exists() else []
    # The last worker observation cannot cancel an explicit postponement of that same run.
    if items and items[-1]["state"]=="postponed" and items[-1]["at"]==row["at"] and items[-1]["id"]==row["id"]:
        return items[-1]
    if not items or items[-1]!=row:
        if items and datetime.fromisoformat(row["at"])<=datetime.fromisoformat(items[-1]["at"]):
            raise ValueError("Snapshot predates the latest saved observation")
        write_json(path,[*items,row])
    return row


def status_text(row,brief=False):
    """Past-tense snapshot. Do not imply this is the current state of a remote worker."""
    stamp = row["at"].replace("T"," ")[:19]+" UTC"
    size = row["size"]
    if row["phase"]=="evaluation":
        detail = f"{(row['mode'] or 'match').upper()} evaluation"
        if row.get("comparison"):
            detail += f" · {row['comparison']}"
        if row.get("checkpoint") and row.get("opponent"):
            detail += f", {row['checkpoint']} checkpoint vs {row['opponent']}"
        if row["scheduled"]:
            detail += f", {row['completed']}/{row['scheduled']} games recorded"
    else:
        phase = "timing" if not row["volume"] else "training"
        steps = f"{row['updates']:,}"
        if "target_updates" in row:
            steps += f"/{row['target_updates']:,}"
        detail = (f"{phase} with {row['trials']}-simulation search, {row['finished']}/{row['blocks']} "
                  f"blocks saved, {steps} optimizer update"+("" if steps=="1" else "s"))
        if row.get("minimum") and not brief:
            detail += f", {row['examples']:,} examples used by AdamW, minimum {row['minimum']} per block"
        elif "examples" in row and not brief:
            detail += f", {row['examples']:,}/{row['target_examples']:,} training positions processed"
        if row["volume"] and not row.get("minimum") and row["finished"]<row["blocks"] and row["positions"]:
            detail += f", {row['positions']:,} collected for a {row['volume']:,}-position sample in this block"
        if "active" in row:
            detail += f", {row['active']}/{row['width']} games entering move {row['ply']} in the current batch"
    text = f"{stamp} · {row['id']} · {size}×{size} {detail} · {row['state']}."
    if not brief:
        r = row["resources"]
        parts = [f"{label} {r[k]:g}{unit}" for k,label,unit in (
            ("gpu_percent","GPU","%"),("vram_mib","VRAM"," MiB"),
            ("cpu_percent","CPU","%"),("ram_gib","system RAM"," GiB")) if r.get(k) is not None]
        if parts:
            text += f" At {r['elapsed_s']/60:.1f} min in this process, "+", ".join(parts)+"."
    if "selfplay" in row:
        from .az_progress import render

        text += render(row["selfplay"],brief)
    if not brief and (p:=row.get("pace")):
        noun = "block" if p["sample"]==1 else "blocks"
        text += (f" At {p['mean_seconds']/60:.1f} min per self-play block over {p['sample']} completed "
                 f"{noun}, projected remaining training time was {p['remaining_seconds']/3600:.2f} h. "
                 "Game lengths vary. Evaluation and publication take additional time.")
    return text


def history_text(history):
    """Retain a reproducible running log while keeping full journal and machine paths local."""
    lines = ["| Observation (UTC) | Elapsed min | GPU % | GPU W | GPU Wh | VRAM MiB | Peak MiB | CPU % | RAM GiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in reversed(history):
        m = row["resources"]
        entries = [str(m.get(k)) if m.get(k) is not None else "—" for k in
                   ("gpu_percent","gpu_w","gpu_wh","vram_mib","peak_mib","cpu_percent","ram_gib")]
        lines.append(f"| {status_text(row,brief=True)} | {m['elapsed_s']/60:.1f} | "+" | ".join(entries)+" |")
    return "\n".join(lines)


def scenarios(volume,groups,blocks=DESIGN["training"]["blocks"]):
    """Repeat each observed group separately. Include the last, sometimes surplus, game batch."""
    return [blocks*math.ceil(volume/g["positions"])*g["seconds"] for g in groups]


def evaluation_time(rows):
    """Scale completed pilot match batches to outstanding assignments, without using scores.

    The pilot and study share the parallelism cap (study_lock). The number of
    openings can change both throughput and the time of the slowest game.
    See docs/audit.md#time-and-resource-estimates for both scenarios.
    """
    pilot = next((r for r in rows if r["kind"]=="development" and r["evaluation"]
                  and len(r["blocks"])==DESIGN["training"]["blocks"]),None)
    done = {r["id"] for r in rows if r["kind"]=="study" and r["evaluation"]}
    pending = [j for j in jobs() if j.run_id not in done]
    if not pilot or not pending:
        return None
    ev = pilot["evaluation"]
    timing = ev["timings"]
    settings = DESIGN["evaluation"]["settings"]
    expected = {f"{m}-{c}-{bot}" for m in ("puct","direct") for c in ("start","final")
                for bot in settings}
    dev_games = len(ev["identity"]["openings"])*2
    parallel = ev["identity"]["spec"]["parallel"]
    if (set(timing)!=expected or not all(math.isfinite(v) and v>0 for v in timing.values())
            or not math.isclose(sum(timing.values()),ev["seconds"],rel_tol=1e-12)
            or ev["executed"]!=len(expected)*dev_games or not 0<dev_games<=parallel):
        raise ValueError("Invalid pilot timing evidence")
    # Average the direct start and finish against the primary two opponents
    # to approximate the extra first-block panel, which the pilot did not play.
    interim = sum(timing[f"direct-{c}-{bot}"] for c in ("start","final") for bot in settings[:2])/2
    searched = sum(v for k,v in timing.items() if k.startswith("puct-"))
    study_games = pending[0].endpoint_games//len(expected)
    if any(j.endpoint_games!=len(expected)*study_games or j.interim_games not in (0,2*study_games)
           for j in pending):
        raise ValueError("Unexpected registered evaluation schedule")
    unit = len(pending)*ev["seconds"]+sum(bool(j.interim_games) for j in pending)*interim
    return {"games":sum(j.games for j in pending),"searched":searched,"direct":ev["seconds"]-searched,
            "reference":pilot["id"],"pilot_width":dev_games,"study_width":parallel,
            "batch_seconds":unit*math.ceil(study_games/parallel),"game_seconds":unit*study_games/dev_games}
