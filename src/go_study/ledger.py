"""Human-readable tables computed only from the registered design and checked game records."""
from itertools import groupby
from statistics import mean

from .calibration import budget
from .registry import DESIGN

MODES = {"puct":"Search","direct":"Direct"}
PANELS = {"primary":"Tactical + UCT","four":"Four bots","five":"Four + KataGo"}


def pilot_table(data,active=None):
    """Derive development effort from the same specs and match schedules used by the workers."""
    from .evaluation import matches, stages
    from .study_lock import development_plan, development_spec
    from .training import BATCH

    done = {r["id"]:r for r in data["runs"]}
    choice = next((r["calibration"]["choice"] for r in reversed(data["runs"]) if r["calibration"]),None)
    if not choice:
        return ""
    plan = development_plan(*choice)
    lines = ["## Development before the study lock","",
             ("Each row restarts Qwen. The numbers are planned budgets. The pilot measures the full loop. "
              "Base checks the full block volume. The shorter controls check the other trainable components "
              "and GPU memory. Their unequal budgets preclude a comparison of playing strength."),"",
             "| Development ID | Weights and move interface | Blocks | Fitted positions | Updates | Matches | Status |",
             "|---|---|---:|---:|---:|---:|---|"]
    for s in plan.values():
        job = s.job
        rid = job.run_id
        train = s.volume*s.blocks
        games = sum(len(matches(s,c)) for _,c in stages(job))
        r = done.get(rid)
        state = "Planned"
        if r:
            label = "Evaluated" if r["evaluation"] else "Training complete"
            state = f"[{label}](experiments/{rid}/experiment.md)"
        if rid==active:
            state = "Logged in progress" if not r else "Evaluation in progress"
        names = {"lora":"LoRA","full":"Full text model","heads":"Frozen text model"}
        output = "Go heads" if job.output=="head" else "move tokens and value head"
        lines.append(f"| {rid} | {names[job.update]}, {output} | {s.blocks} | {train:,} | "
                     f"{train//BATCH:,} | {games:,} | {state} |")
    lines += ["",("Every training decision uses standard search. Each evaluation checks the start and finish "
                  "with search first, then directly, on disjoint development openings against all settings. "
                  "See the [protocol](preregistration.md#pilot-and-final-lock), [source](../src/go_study/study_lock.py) "
                  "and [lock procedure](../docs/reproduce.md#study-lock). No row counts toward the study.")]
    from .challenges import EXTRA, choose_repeat, next_case

    observed = data.get("challenges",[])
    eligible = next_case(observed)
    lines += ["","### Conditional Gumbel training","",
              ("These are separate development interventions with the same initial export as the corresponding "
               "first-block player. Both actors at evaluation use ordinary PUCT first and direct play second. "
               "The counts below exclude any repeat. [Decision rule](reviews/21-chess-transfer.md)."),"",
              "| Run | Fitted positions | Updates | Head-to-head games | Status |",
              "|---|---:|---:|---:|---|"]
    for case in EXTRA:
        spec = development_spec(case.stage,*choice)
        rid = spec.job.run_id
        n = sum(len(batch) for _,batch in case.plan(spec.size))
        state = "Conditional"
        if any(x["id"]==case.name for x in observed):
            state = f"[Compared](experiments/{case.name}/experiment.md)"
        elif rid in done:
            state = f"[Training complete](experiments/{rid}/experiment.md)"
        elif rid==active:
            state = "Training"
        elif choose_repeat(observed):
            state = "Not triggered"
        elif eligible==case:
            state = "Next comparison"
        lines.append(f"| {rid} | {spec.volume:,} | {spec.volume//BATCH:,} | {n:,} | {state} |")
    return "\n".join(lines)


def runtime_table(data):
    """Keep a failed correctness check distinct from an estimate of GPU speed."""
    if data is None:
        return ""
    from statistics import median

    from .throughput import decision

    result = decision(data)
    if result!=data["decision"]:
        raise ValueError("The published execution choice disagrees with the measurements")
    lines = ["## Inference execution check","",
             ("[Prospective rule](amendments.md) · [Measurements](../results/runtime.json) · "
             "[Implementation](../src/go_study/throughput.py)"),""]
    if data.get("failure"):
        return "\n".join(lines+[(f"CUDA graph replay disabled. The comparison stopped with `{data['failure']}`. "
                                "There is no valid speed estimate. The pilot uses ordinary execution.")])
    lines += ["| Positions per call | Ordinary median (ms) | Graph median (ms) |","|---:|---:|---:|"]
    for row in data["measurements"]:
        lines.append(f"| {row['batch']} | {1000*median(row['eager']):.2f} | {1000*median(row['graph']):.2f} |")
    state = "enabled" if result["enable"] else "disabled"
    lines += ["",(f"Ratio of summed medians {result['speedup']:.2f}×. Extra reserved GPU memory "
              f"{data['reserved_extra_mib']:.1f} MiB. CUDA graph replay {state} for the post-trained pilot. "
              "The measurements exclude initial graph capture and gradient updates.")]
    return "\n".join(lines)


def timing_table(records):
    """Repeat the registered calculation before showing a timing choice."""
    rows = [r for r in records if r["kind"]=="timing"]
    if not rows:
        return ""
    latest = rows[-1]["calibration"]
    observed = {int(size):groups for size,groups in latest["groups"].items()}
    choice = budget(observed)
    if list(choice or [])!=list(latest["choice"] or []):
        raise ValueError("Timing decision disagrees with the preregistration")
    lines = ["## Board and training volume","","| Board | Group | Selected | Seconds | Selected per second |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        n = row["size"]
        for i,b in enumerate(observed[n],1):
            lines.append(f"| [{n}×{n}](../results/runs/{row['id']}.json) | {i} | {b['examples']:,} | "
                         f"{b['seconds']:.3f} | {b['examples']/b['seconds']:.4f} |")
    cfg = DESIGN["calibration"]
    training = DESIGN["training"]
    for size,groups in observed.items():
        seconds = max(g["seconds"] for g in groups)
        hours = seconds*training["blocks"]/3600
        lines.extend(["",(f"On {size}×{size} the slowest group took {seconds:.3f} seconds. Repeating it "
                      f"{training['blocks']} times gives {hours:.2f} hours for the board decision. "
                      f"The registered limit is {cfg['hours']} hours.")])
    if choice:
        size,volume = choice
        slow = min(g["examples"]/g["seconds"] for g in observed[size])
        total = training["blocks"]*volume
        lines.extend(["",(f"The [timing rule](preregistration.md#pilot-and-final-lock) selected **{size}×{size}**. "
                      f"Multiplying the slowest unrounded rate (displayed as {slow:.4f} selected positions "
                      f"per second) by {cfg['block_seconds']:,} seconds and rounding down to batches of "
                      f"{training['batch']} with a one-batch minimum gives **{volume:,} positions per block**. "
                      f"Each full run has {total:,} examples over {total//training['batch']:,} updates. "
                      "Duration estimates must also include any extra groups needed to fill a block.")])
    else:
        lines.extend(["","The registered fallback requires another timing measurement."])
    return "\n".join(lines)


def learning_table(row):
    """Keep the changing actor and its search teacher distinct in the reported minibatch means."""
    if not row.get("metrics"):
        return ""
    lines = ["## Fitting the policy and value","",
             "| Block | Updates | Total loss | Policy | Value MSE | KL | Network entropy | Target entropy | Top agreement |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ("loss","policy","value_mse","kl","entropy","target_entropy")
    for block,updates in groupby(row["metrics"],key=lambda step:step["block"]):
        steps = list(updates)
        cells = " | ".join(f"{mean(m[key] for m in steps):.3f}" for key in keys)
        agreement = mean(m["top1"] for m in steps)
        lines.append(f"| {block} | {len(steps)} | {cells} | {agreement:.1%} |")
    lines += ["",("Each cell averages the recorded minibatch means within a block. "
                  "The [total loss](../../../src/go_study/learning.py) adds policy cross-entropy to the mean "
                  "squared error (MSE) of the signed outcome estimate. [Entropy](https://docs.scipy.org/doc/"
                  "scipy/reference/generated/scipy.stats.entropy.html) measures how spread out the legal move "
                  "probabilities are, in nats. KL measures divergence from the target to the network. "
                  "It equals policy cross-entropy minus target entropy before rounding. Top agreement compares "
                  "the most likely legal moves, taking the [first maximum](https://docs.pytorch.org/docs/2.16/"
                  "generated/torch.argmax.html) on ties. Agreement is a training measure, distinct from win rate. "
                  "Both the positions and the targets can change between blocks.")]
    return "\n".join(lines)


def block_table(row):
    """Distinguish raw decisions, accepted examples, model calls and outcomes by game."""
    lines = ["| Block | Games | Positions | Selected | Unused | Qwen evaluations | Seconds | Selected/s |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    extra = ["| Block | Black wins / draws / White wins | Passes | Two-move games | Mean root support |",
             "|---:|---:|---:|---:|---:|"]
    for b in row["blocks"]:
        pos,used = b["positions"],b["examples"]
        lines.append(f"| {b['block']} | {b['games']:,} | {pos:,} | {used:,} | {pos-used:,} | "
                     f"{b['evaluations']:,} | {b['seconds']:.3f} | {used/b['seconds']:.4f} |")
        support = "—" if b["mean_visited"] is None else f"{b['mean_visited']:.3f}"
        extra.append(f"| {b['block']} | {b['black']} / {b['draws']} / {b['white']} | "
                     f"{b['passes']:,} | {b['two_pass_games']:,} | {support} |")
    return ("\n".join(lines)+"\n\nPositions include all completed game moves. Selected positions enter "
            "optimization once. Evaluation counts sum individual root and leaf predictions in the stored "
            "searches. A batched forward can evaluate several positions. Relabeled games retain the parent "
            "search work. They add separate teacher calls.\n\n"+"\n".join(extra)+
            "\n\nRoot support counts distinct actions visited in a search, averaged across decisions. "
            "A two-move game ends with two immediate passes. These observations describe how the data "
            "were generated. Self-play results cannot measure improvement over a fixed opponent.")


def match_table(ev):
    """Report each color, checkpoint, opponent and threshold without promoting a secondary result."""
    if not ev:
        return ""
    lines = ["## Matched evaluation","",
             (f"We recorded {ev['executed']:,} of {ev['scheduled']:,} scheduled games in "
             f"{ev['seconds']/60:.2f} minutes of match batches. Each color score is a percentage of "
             "available match points. A draw earns half a point."),"",
             "| Mode | Weights | Opponent | Win / draw / loss | Black | White | Combined |",
             "|---|---|---|---:|---:|---:|---:|"]
    for mode,label in MODES.items():
        for name,value in ev["scores"][mode].items():
            for bot,g in value["opponents"].items():
                lines.append(f"| {label} | {name} | {bot} | {g['wins']} / {g['draws']} / {g['losses']} | "
                             f"{g['black']:.2f}% | {g['white']:.2f}% | {g['score']:.2f}% |")
    lines.extend(["","| Mode | Panel | Start | Final | Gain (pp) | >0 | ≥5 | ≥10 | Restricted gain (pp) |",
                  "|---|---|---:|---:|---:|---|---|---|---:|"])
    for mode,label in MODES.items():
        for key,panel in PANELS.items():
            score = ev["gains"][mode][key]
            flags = " | ".join("Yes" if score[t] else "No" for t in ("positive","ge5","ge10"))
            filtered = ev["sensitivity_gains"][mode].get(key)
            reduced = f"{filtered['delta']:+.2f}" if filtered else "—"
            lines.append(f"| {label} | {panel} | {score['start']:.2f}% | {score['final']:.2f}% | "
                         f"{score['delta']:+.2f} | {flags} | {reduced} |")
    audit = ev["overlap"]
    note = (f"{audit['remaining']} openings remain." if audit["remaining"] else
            "No openings remain, so the restricted change is undefined.")
    lines.extend(["",(f"The primary calculation retains every opening. The restricted estimate excludes "
                  f"{len(audit['families'])} opening families also seen during training. {note} "
                  "The five-opponent panel averages the two KataGo settings first. Only the original "
                  "direct-play primary statistic of registered Base A seeds determines the study verdict. "
                  "See the [protocol](../../preregistration.md#decision-and-uncertainty).")])
    return "\n".join(lines)
