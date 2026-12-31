"""One evidence path for all published tables, figures, pilot notes, site and manuscript."""
from dataclasses import asdict
from statistics import mean

from . import az_greedy, az_interrupted, az_opening, az_report, decode_report, flow_check, partition_report
from .analysis import check_panel_summary, study
from .contrasts import report as paired_report
from .evidence import frames
from .ledger import block_table, learning_table, match_table, pilot_table, runtime_table, timing_table
from .progress import HISTORY, evaluation_time, history_text, scenarios, status_text
from .records import read_json, write_json
from .recovery import SUMMARY
from .recovery import check as check_recovery
from .recovery import note as recovery_note
from .registry import DESIGN, RESULTS, ROOT, Job, jobs, overview
from .search_report import check as check_search
from .search_report import note as search_note
from .search_report import report as search_report

REPORTS = ROOT/"reports"
DOCS = ROOT/"docs"
GIT = "https://github.com/"+DESIGN["github"]
SITE = "https://burnycoder.github.io/"+DESIGN["github"].split("/")[-1]+"/"
HUB = "https://huggingface.co/datasets/"+DESIGN["hub"]
COLLECTION = "https://huggingface.co/collections/"+DESIGN["collection"]
LABELS = {"A":"Self-play","B":"Token moves","C":"Relabel A","D":"Relabel B","E":"Imitate, head",
          "F":"Imitate, tokens","G":"Gumbel","H":"Heads only","X":"Full training"}


def replace_section(text,key,content):
    """Update an explicit region and preserve all surrounding user edits."""
    a,b = f"<!-- begin {key} -->",f"<!-- end {key} -->"
    if text.count(a)!=1 or text.count(b)!=1 or text.index(a)>=text.index(b):
        raise ValueError(f"Missing or duplicated section {key}")
    return text.split(a)[0]+a+"\n"+content.strip()+"\n"+b+text.split(b)[1]


def save(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text.strip()+"\n",encoding="utf-8",newline="\n")


def update(path,key,text):
    save(path,replace_section(path.read_text(encoding="utf-8"),key,text))


def collect(records):
    """Validate identities against the original register before computing any study statistic."""
    fixture = read_json(RESULTS/"rehearsal.json")
    rows = jobs()
    expected = {j.run_id:j for j in rows}
    counts = overview()
    observed, evaluated, all_runs, seen = {},{},[],set()
    example = {"kind":"scripted","label":fixture["label"],**frames(fixture["game"])}
    stamp = fixture["at"]
    for raw in records:
        if raw.get("kind")=="scripted" or "training" not in raw:
            raise ValueError("An engineering fixture cannot enter the study")
        cfg,train,ev = raw["config"],raw["training"],raw.get("evaluation")
        job = cfg["job"]
        run = job["run_id"]
        dev = job["band"]==0
        if (run in seen or train["run_id"]!=run or not raw["reload"]["matched"]
                or (dev and (job["seed"] not in DESIGN["development"] or not run.startswith("dev-")))
                or (not dev and (run not in expected or asdict(expected[run])!=job))):
            raise ValueError("Unexpected or duplicate training evidence")
        if ev is not None:
            if not cfg["volume"]:
                raise ValueError("Timing runs cannot have match results")
            check_panel_summary(Job(**job),ev)
        seen.add(run)
        if not dev:
            observed[run] = train
            if ev:
                evaluated[run] = ev
        kind = "study" if not dev else ("timing" if not cfg["volume"] else "development")
        stamp = (ev or train)["completed_at"]
        item = {"id":run,"kind":kind,"start":job["start"],"arm":job["arm"],"seed":job["seed"],
                "source":job["block_one"],"search":job["search"],"size":cfg["size"],"t":train["seconds"],
                "games":sum(x["games"] for x in train["blocks"]),"examples":train["examples"],
                "updates":train["updates"],"blocks":train["blocks"],"metrics":train["metrics"],
                "resources":train.get("resources",{}),"restarts":train.get("reset_count",0),"evaluation":ev,"calibration":raw.get("calibration"),
                "audit":raw.get("audit"),"teacher":raw.get("teacher"),"at":stamp,"model":raw["model"]["checkpoint"]["id"],
                "trainable":sum(raw["model"]["trainable"].values()),"parameters":raw["model"]["parameters"],
                "revision":raw["model"]["revision"],"graphs":raw["model"].get("inference_graphs",False)}
        if raw.get("matched_search"):
            item["matched_search"] = raw["matched_search"]
        if ev:
            from .paired_play import check as check_paired

            check_paired(raw["paired"],cfg,ev,raw["reload"]["exports"])
            item["paired"] = raw["paired"]
        diagnostic = RESULTS/"search"/f"{run}.json"
        if diagnostic.exists():
            item["search_diagnostics"] = read_json(diagnostic)
            check_search(raw,item["search_diagnostics"])
        all_runs.append(item)
        example = {"kind":kind,"label":run,**frames(raw["example"])}
    groups = []
    for name in DESIGN["pure"]+DESIGN["relabel"]+DESIGN["imitate"]:
        start,arm = name.split("-")
        ids = [r.run_id for r in rows if r.start==start and r.arm==arm]
        linked = [evaluated[k] for k in ids if k in evaluated]
        effect = {m:mean(x["gains"][m]["primary"]["delta"] for x in linked) if linked else None
                  for m in ("puct","direct")}
        groups.append({"id":name,"start":start,"arm":arm,"label":LABELS[arm],"jobs":len(ids),
                       "trained":sum(i in observed for i in ids),"evaluated":len(linked),**effect})
    counts.update(trained=len(observed),evaluated=len(evaluated),
                  initial=sum(r.band==1 and r.run_id in evaluated for r in rows),
                  later=sum(r.band>1 and r.run_id in evaluated for r in rows),
                  releases=len(observed)+len(evaluated),development=len(all_runs)-len(observed),
                  played=sum(e["executed"] for e in evaluated.values()))
    return {"at":stamp,"counts":counts,"runs":all_runs,"arms":groups,"example":example,
            "checks":{k:fixture["tests"][k] for k in ("passed","seconds")},
            "assessment":study(evaluated),"simulations":DESIGN["search"]["simulations"],
            "batch_size":DESIGN["training"]["batch"],
            "boards":DESIGN["calibration"]["boards"],"threshold":DESIGN["evaluation"]["threshold_pp"]}


def fmt(x,digits=2):
    return "Pending" if x is None else f"{x:+.{digits}f}"


def scores(row,mode):
    if not row.get("evaluation"):
        return "Timing only" if row["kind"]=="timing" else "Pending"
    result = row["evaluation"]["gains"][mode]["primary"]
    return f"{result['start']:.2f}% → {result['final']:.2f}% ({fmt(result['delta'])} pp)"


def progress(data):
    c = data["counts"]
    first = c["bands"][0]
    later = c["jobs"]-first
    return (f"**{c['evaluated']}/{c['jobs']} study runs evaluated** · {c['initial']}/{first} initial · "
            f"{c['later']}/{later} deferred · {c['trained']} study models trained · "
            f"{c['jobs']-c['evaluated']} evaluations outstanding · {c['development']} development "
            f"{'run' if c['development']==1 else 'runs'} trained.")


def findings(data):
    """Do not substitute timing or training diagnostics for held-out gains."""
    c = data["counts"]
    if not data["runs"]:
        return (f"The first model-free test suite passed {data['checks']['passed']} checks. "
                "The example game uses a scripted player. Qwen has no measured score yet.")
    last = data["runs"][-1]
    result = (f"Latest numerical run **{last['id']}**. It completed {last['games']:,} games and "
              f"{last['updates']:,} optimizer updates in {last['t']/60:.1f} minutes of recorded block time. ")
    if last["kind"]=="timing":
        choice = last["calibration"]["choice"]
        decision = (f"The timing rule selects {choice[0]}×{choice[0]} and {choice[1]:,} positions per block."
                    if choice else "The registered timing rule calls for a 7×7 repeat.")
        return result+decision+" This measures throughput only."
    if last["evaluation"]:
        result += f"Primary pair with search {scores(last,'puct')}. Direct play {scores(last,'direct')}. "
        if all(x["primary"]["start"]==x["primary"]["final"]==0 for x in last["evaluation"]["gains"].values()):
            result += ("Both players lost every game against the tactical bot and classical search "
                       "in both modes. These results cannot rank the two checkpoints. ")
    else:
        result += ("Only the separate head-to-head comparison is scheduled for this search intervention. "
                   if last.get("matched_search") else "Scores against the fixed opponents are pending. ")
    if last["kind"]!="study":
        result += "This is development evidence only."
    elif c["evaluated"]:
        d = data["assessment"]["decisions"]["base-A"]
        result += f"Base A successes so far {d['successes']}/{d['observed']}. Verdict {d['verdict']}."
    return result


def arm_table(data):
    lines = ["| Starting weights | Arm | Intervention | Trained | Evaluated | Search Δ | Direct Δ |",
             "|---|---|---|---:|---:|---:|---:|"]
    for a in data["arms"]:
        lines.append(f"| {a['start'].title()} | {a['arm']} | {a['label']} | {a['trained']}/{a['jobs']} | "
                     f"{a['evaluated']}/{a['jobs']} | {fmt(a['puct'])} | {fmt(a['direct'])} |")
    return "\n".join(lines)


def run_table(data,link=False):
    lines = ["| Run | Type | Board | Games | Updates | Minutes | Search | Direct |",
             "|---|---|---:|---:|---:|---:|---|---|"]
    for r in data["runs"]:
        name = f"[{r['id']}]({r['id']}/experiment.md)" if link else r["id"]
        lines.append(f"| {name} | {r['kind']} | {r['size']}×{r['size']} | {r['games']:,} | "
                     f"{r['updates']:,} | {r['t']/60:.1f} | {scores(r,'puct')} | {scores(r,'direct')} |")
    if not data["runs"]:
        lines.append("| Post-trained A | First timing run | 9×9 | Pending | Pending | Pending | Pending | Pending |")
    return "\n".join(lines)


def resources(row):
    info = row["resources"]
    peaks = info.get("peaks",{})
    keys = [("gpu_percent","GPU %"),("vram_mib","VRAM MiB"),("cpu_percent","CPU %"),
            ("ram_gib","system RAM GiB"),("rss_gib","process GiB"),("gpu_w","GPU W")]
    peak = ", ".join(f"{label} {peaks.get(k,'unavailable')}" for k,label in keys)
    cost = (f"{info['gpu_energy_cost']:.4f} {info.get('currency','')}" if "gpu_energy_cost" in info
            else "unknown without a tariff")
    scope = ("These readings cover the last training process only. Earlier intervals and work lost "
             "to a checkpoint failure are separate. " if row.get("restarts") else "")
    return (scope+f"Sampled peaks for {row['id']} on the local GPU process interval include {peak}. "
            f"Estimated whole-GPU energy {info.get('gpu_wh','unavailable')} Wh. Electricity cost {cost}. "
            "These readings include other GPU use and exclude CPU energy. No cloud job was billed.")


def forecast(data):
    """Separate measured timing from a deliberately conditional extrapolation."""
    completed = data["runs"]
    if not completed:
        return ("No complete timing estimate yet. The pilot target is 12 hours. The one-week study target may "
                "extend. Check the first update, each group and the export before starting the pilot.")
    timing = [r for r in completed if r.get("calibration")]
    if not timing or not timing[-1]["calibration"]["choice"]:
        return "The board and fixed volume require the next timing group. No full-study estimate yet."
    main = [r for r in completed if len(r["blocks"])==DESIGN["training"]["blocks"]]
    if main:
        rate = mean(r["t"] for r in main)/3600
        basis = "mean recorded time per complete training run"
    else:
        size,volume = timing[-1]["calibration"]["choice"]
        times = scenarios(volume,timing[-1]["blocks"])
        lo,hi = min(times)/3600,max(times)/3600
        remaining = data["counts"]["jobs"]-data["counts"]["trained"]
        return (f"Repeating each measured {size}×{size} group until a block covers {volume:,} positions gives "
                f"{lo:.2f}–{hi:.2f} h per model and {lo*remaining:,.0f}–{hi*remaining:,.0f} h if every remaining "
                "assignment ran at these speeds. These are scenarios, not a confidence interval. They charge "
                "a whole final group including surplus updates. Actual game lengths and update costs may vary. "
                "Evaluation, releases and downtime are additional. Recheck after each completed block.")
    c = data["counts"]
    return (f"Conditional training projection is {rate:.2f} h per model and "
            f"{rate*(c['jobs']-c['trained']):,.1f} h for untrained assignments using the {basis}. "
            "This excludes evaluations, teacher generation, uploads and interruptions. Other architectures "
            "can have different costs. Check each block and after interruptions.")


def projection(data):
    """Report the full registered workload separately from the training-only estimate."""
    estimate = forecast(data)
    time = evaluation_time(data["runs"])
    if not time:
        return estimate
    remaining = data["counts"]["jobs"]-data["counts"]["trained"]
    training = mean(r["t"] for r in data["runs"] if len(r["blocks"])==DESIGN["training"]["blocks"])
    total = training*remaining
    batch,game = time["batch_seconds"],time["game_seconds"]
    return (estimate+f" In {time['reference']}, searched matches took {time['searched']/60:.1f} min "
            f"and direct matches {time['direct']/60:.1f} min. Scaling from {time['pilot_width']} to "
            f"{time['study_width']} games per batch for {time['games']:,} outstanding study games "
            f"gives {batch/3600:,.0f} h of matches at fixed time per batch or {game/3600:,.0f} h "
            f"at fixed time per game. Including training gives {(total+batch)/86400:.1f} or "
            f"{(total+game)/86400:.1f} continuous days, respectively. Neither scenario is a bound.")


def study_text(data,*,goal=True):
    """The same human-readable status appears above all comparison tables."""
    text = progress(data)+"\n\n"+findings(data)
    if data.get("snapshot"):
        text += "\n\n**Last operational snapshot** · "+data["snapshot"]
    if data.get("duel"):
        from .duel_report import note
        from .language_report import baseline

        pilot = data["duel"]["source"]
        text = ("**Post-trained pilot** · "+note(data["duel"])+"\n\n**Did it beat random play?** "+
                baseline(data)+f" [Random opponent]({GIT}/blob/main/reports/experiments/{pilot}/experiment.md) · "
                f"[Pass counts]({GIT}/blob/main/reports/experiments/head-to-head/experiment.md"
                "#passes-after-the-opening)\n\n"+text)
    if data.get("challenges"):
        from .challenge_report import summary

        text = summary(data["challenges"])+"\n\n"+text
    if data.get("projection"):
        text += "\n\n**Time estimate** · "+data["projection"]
    if goal:
        if data.get("matches_summary"):
            from .match_overview import markdown
            text = markdown(data["matches_summary"]["rows"])+"\n\n"+text
        if numeric:=data.get("numeric_status"):
            text = f"**{numeric}** [Written scores]({az_report.link(az_report.DIGIT_RUN)})\n\n"+text
        if terminal:=data.get("terminal_status"):
            text = f"**{terminal}** [Pass outcomes]({az_report.link(az_report.TERMINAL_RUN)})\n\n"+text
        text = f"**{data.get('primary_status',az_report.note(data.get('az')))}** [Evidence]({az_report.LINK})\n\n"+text
        text = ("**Primary experiment** · The prompt requests an English explanation. After the response, "
                "Qwen’s own vocabulary gives a legal policy and a value for the mover. MCTS selects one move. "
                "AdamW updates only LoRA from root visits and game outcomes. First use the probabilities of Qwen tokens, "
                "then test written scores and a value in tokens. If the probability player fails either majority, "
                f"first try [learning from proven pass outcomes]({GIT}/blob/main/reports/terminal-protocol.md). "
                "Can it beat uniform random play before Go training? Can reinforcement learning make it "
                "beat its own starting checkpoint with equal search on both sides? Test both colors and "
                "repeat the first searched majority on new openings. "
                f"[Language experiment]({GIT}/blob/main/reports/runs.md#one-reason-and-one-move) · "
                f"[Head-to-head schedule]({GIT}/blob/main/reports/runs.md#head-to-head-priority) · "
                f"[Verify a released player]({GIT}/blob/main/docs/audit.md#primary-language-player)\n\n"+text)
    if goal and (hold:=data.get("postponement")):
        text = (hold_note(hold)+"\n\n"+hold["detail"]+"\n\n"+hold["hardware"]+"\n\n"
                "No completion date is set. The durations below are conditional estimates for the "
                "original study schedule. They exclude the language experiments.\n\n"+text)
    if goal and data.get("review"):
        text += ("\n\n[Independent scientific review]("+GIT+"/blob/main/reports/reviews/independent-audit.md) · "
                 "The numerical comparisons measure single development runs. The registered cross-seed "
                 "test and the language player's match screen have separate decision rules. "
                 "[Recount and limitations]("+GIT+"/blob/main/reports/reviews/evidence-audit.md) · "
                 "**Unverified** in this audit are the historical CPU prediction differences. "
                 "The saved comparison lacks the full CPU vectors. No conclusion relies on those differences.")
    return text


def hold_note(hold):
    """Use one dated status in the README, run schedule, study plan and Hub card."""
    if not hold:
        return ""
    return (f"**{hold['date']} · {hold['summary']}** "
            f"[Saved state]({GIT}/blob/main/results/checks/language-postponed.json) · "
            f"[What remains]({GIT}/blob/main/reports/reviews/59-postponement.md)")


def experiment(row,has_values=False):
    """Retain a complete per-run trail with numeric settings and direct links to primary evidence."""
    rid,kind = row["id"],row["kind"]
    path = REPORTS/"experiments"/rid
    folder = f"../../../results/runs/{rid}.json"
    details = match_table(row["evaluation"])
    if row.get("paired"):
        from .match_report import overview as match_overview
        from .match_report import report as paired_moves

        details += "\n\n"+paired_moves(row)
    if details and "resources" in row["evaluation"]:
        details += "\n\nEvaluation. "+resources({"id":rid,"resources":row["evaluation"]["resources"]})
    interpretation = ("This is a board-selection timing exercise, with no playing-strength test."
                      if kind=="timing" else "Only paired matches can establish a change in measured playing strength.")
    learned = interpretation
    if row["evaluation"]:
        learned += f" Searched play {scores(row,'puct')}. Direct play {scores(row,'direct')}."
    elif kind!="timing":
        learned += (" See the [head-to-head comparisons](../../runs.md#head-to-head-priority)."
                    if row.get("matched_search") else " Fixed-opponent matches are pending.")
    if has_values:
        learned += " [Outcome predictions, ending decisions and examples](values.md)."
    if row["metrics"]:
        a,b = row["metrics"][0],row["metrics"][-1]
        learned += (f" First and last minibatch losses were {a['loss']:.4f} and {b['loss']:.4f}. "
                    "These batches differ. They cannot isolate the effect of learning.")
    if matched:=row.get("matched_search"):
        from .gumbel_audit import detail

        learned += "\n\n"+detail(matched)
    if diagnostic:=row.get("search_diagnostics"):
        save(path/"search.md",search_report(diagnostic))
        learned += "\n\n"+search_note(diagnostic)+" [Opening analysis and all blocks](search.md)."
    observed = ""
    if row["audit"]:
        audit = row["audit"]
        r = audit["replay"]
        largest = max(r["maximum_error"].values())
        observed = (f"## Verifying the reinforcement learning update\n\n"
                    f"We reconstructed the policy, value and total losses for all {r['steps']:,} steps "
                    f"from {r['examples']:,} signed game positions. Largest absolute error {largest:.3g}. "
                    f"[Recompute from the public outputs](../../../docs/audit.md) · "
                    f"[Training data]({HUB}/tree/main/runs/{rid})\n\n"
                    "| Start to checkpoint | Component | Changed | Total | L2 distance |\n"
                    "|---|---|---:|---:|---:|")
        for stage,groups in audit["changes"].items():
            for component,values in groups.items():
                label = "Effective LoRA matrices" if component=="adapters" else component.title()+" entries"
                n = values.get("parameters",values.get("modules"))
                observed += (f"\n| {stage} | {label} | {values['changed']:,} | {n:,} | "
                             f"{values['l2']:.6g} |")
        observed += ("\n\nThe table counts changed scalar entries and, separately, changed LoRA products. "
                     "The L2 distance measures the magnitude of the change in each group. It has no direct "
                     "interpretation in units of Go strength.")
    save(path/"experiment.md",f"""# {rid}

[{kind.title()} record]({folder}) · [Settings](../../../protocol/study.toml) · [Learning notes](learnings.md)

Start {row['model']}, arm {row['arm']}, seed {row['seed']}, {row['size']}×{row['size']} Go. First block source {row['source']}. Training search {row['search']}. See [the registered comparison](../../preregistration.md) for hyperparameters and rationale. Total training time in recorded blocks was {row['t']/60:.2f} minutes.

The player has {row['trainable']:,} trainable entries out of {row['parameters']:,} parameters, including its adapters and output layers where present. [Code at training start]({GIT}/tree/{row['revision']}). CUDA graph replay was {"enabled for matching inference shapes" if row["graphs"] else "disabled"}.

{resources(row)}

{learned}

{observed}

![Loss and reward curves for {rid}](../../../docs/assets/training-{rid}.png)

## Training blocks

{block_table(row)}

{learning_table(row)}

{details}
""")
    if row.get("paired"):
        learned += "\n\n"+match_overview(row["paired"],row["evaluation"])
    save(path/"learnings.md",f"""# Observations from {rid}

{learned}

[Record and measurements]({folder}) · [Experiment](experiment.md) · [Methods](../../standardized-methods-review.md)
""")


def render_reports(data,history=()):
    c = data["counts"]
    main = study_text(data)
    for path in (ROOT/"README.md",REPORTS/"plan.md",REPORTS/"runs.md"):
        update(path,"hold",hold_note(data.get("postponement")))
    run = run_table(data)
    comparison = arm_table(data)
    report = REPORTS/"experiments"
    az = data.get("az")
    status = data.get("primary_status",az_report.note(az))
    opening = data.get("language_opening")
    from . import az_first

    late = data.get("late_passes")
    experiment_status = status
    if held:=data.get("postponement"):
        experiment_status = hold_note(held)+"\n\n"+held["detail"]+"\n\n"+status
    az_report.write(az,report/az_report.NAME,experiment_status,opening,data.get("early_passes"),
                    first=data.get("az_first"),late=late)
    extra_records = [(f"[Primary language experiment]({az_report.NAME}/experiment.md) · "
                     f"[Lessons]({az_report.NAME}/learnings.md)")]
    entry = az_report.brief(az,status)
    if held:
        entry = held["detail"]+"\n\n"+entry
    if first:=data.get("az_first"):
        entry += "\n\n"+az_first.brief(first,complete=bool(az))
    if diagnostic:=data.get("early_searches"):
        entry += (f"\n\n{diagnostic} [Saved visits](results/checks/language-search-prefix.json) · "
                  "[How the replay works](reports/reviews/48-search-replay.md).")
    arm = az_report.TERMINAL_RUN
    terminal = data.get("terminal")
    terminal_status = data.get("terminal_status",az_report.note(terminal,arm))
    az_report.write(terminal,report/arm,terminal_status,run=arm,first=data.get("terminal_first"))
    extra_records.append(f"[Learning from pass outcomes]({arm}/experiment.md) · [Lessons]({arm}/learnings.md)")
    entry += "\n\n"+az_report.brief(terminal,terminal_status)
    entry += (f" [How the targets change](reports/terminal-protocol.md) · "
              f"[CPU replay and training evidence]({az_report.link(arm)})")
    if first:=data.get("terminal_first"):
        entry += "\n\n"+az_first.brief(first,complete=bool(terminal))
    numbers = data.get("numbers")
    numeric = az_report.DIGIT_RUN
    n_status = data.get("numeric_status",az_report.note(numbers,numeric))
    az_report.write(numbers,report/numeric,n_status,run=numeric,first=data.get("numbers_first"))
    extra_records.append(f"[Written move scores and value]({numeric}/experiment.md) · [Lessons]({numeric}/learnings.md)")
    entry += "\n\n"+az_report.brief(numbers,n_status)
    if first:=data.get("numbers_first"):
        entry += "\n\n"+az_first.brief(first,complete=bool(numbers))
    if not numbers:
        entry += f" [Protocol](reports/numeric-protocol.md) · [Progress]({az_report.link(numeric)})"
    if widths:=data.get("input_widths"):
        entry += f"\n\n{widths} [Replay and gradient check](reports/reviews/44-long-replay.md)."
    if progress:=data.get("scheduling"):
        entry += (f"\n\n{progress} [Measurements](results/checks/{az_report.SCHEDULE.name}) · "
                  "[Schedule and safeguards](reports/reviews/39-continuous-search.md).")
    elif pause:=data.get("first_pause"):
        entry += f"\n\n{pause} [Saved games and lengths](results/checks/{az_report.PAUSE.name})."
    if late:
        from . import az_late

        entry += "\n\n"+az_late.markdown(late)
        # The comparison and the three boards appear together at the top of the README.
    if early:=data.get("early_passes"):
        from .az_early import markdown as paired_passes

        entry += "\n\n"+paired_passes(early["games"])
        entry += "\n\n![First and second passes on both boards](docs/assets/early-passes.png)"
    if sample:=data.get("sampled_failure"):
        az_greedy.write_sample(sample,report/sample["id"])
        extra_records.append(f"[Sampling failure]({sample['id']}/experiment.md) · "
                             f"[Lessons]({sample['id']}/learnings.md)")
        sample_link = f"reports/experiments/{sample['id']}/experiment.md"
        entry += (f"\n\n**What the diagram prompt got wrong.** {sample['summary']} "
                  f"{sample['check']} [Exact response and memory use]({sample_link}).")
    if opening:
        entry += "\n\n"+az_opening.markdown(opening)
        entry += ("\n\n![Opening move, all visited points and policy before and after search]"
                  "(docs/assets/first-language.png)")
    if greedy:=data.get("greedy_language"):
        az_greedy.write(greedy,report/greedy["id"])
        extra_records.append(f"[Greedy decoding]({greedy['id']}/experiment.md) · "
                             f"[Lessons]({greedy['id']}/learnings.md)")
        prior = az_greedy.markdown(greedy)
        if opening:
            prior = "<details><summary>Earlier greedy run and its full explanation</summary>\n\n"+prior+"\n\n</details>"
        entry += "\n\n"+prior
    if stop:=data.get("stopped_language"):
        az_interrupted.write(stop,report/stop["id"])
        extra_records.append(f"[Interrupted experiment]({stop['id']}/experiment.md) · "
                             f"[Lessons]({stop['id']}/learnings.md)")
        entry += (f"\n\n**Why remove the cutoff?** {stop['summary']} The first response ended mid-sentence "
                  f"at `{stop['reason']}`. [All saved positions](results/checks/language-cap.json).")
    if timing:=data.get("decode"):
        decode_report.write(timing,report/timing["id"])
        extra_records.append(f"[Decoder timing]({timing['id']}/experiment.md) · "
                             f"[Lessons]({timing['id']}/learnings.md)")
        entry += f"\n\n**Decoding time.** {timing['summary']} [Measurements]({decode_report.LINK})."
    if compact:=data.get("compact_decode"):
        decode_report.write(compact,report/compact["id"])
        extra_records.append(f"[Isolated decoder timing]({compact['id']}/experiment.md) · "
                             f"[Lessons]({compact['id']}/learnings.md)")
        entry += (f"\n\n**Every active batch size.** {compact['summary']} "
                  f"[Measurements](reports/experiments/{compact['id']}/experiment.md).")
    if runtime:=data.get("partition"):
        partition_report.write(runtime,report/runtime["id"])
        extra_records.append(f"[Decoder projections]({runtime['id']}/experiment.md) · "
                             f"[Lessons]({runtime['id']}/learnings.md)")
        entry += (f"\n\n**Generating to the end of each reply.** {runtime['summary']} "
                  f"[Measurements](reports/experiments/{runtime['id']}/experiment.md).")
    if previous:=data.get("flow_prior"):
        flow_check.write(previous,report/previous["id"])
        extra_records.append(f"[First scheduling check]({previous['id']}/experiment.md) · "
                             f"[Lessons]({previous['id']}/learnings.md)")
        entry += f"\n\n{previous['summary']} [First test](reports/experiments/{previous['id']}/experiment.md)."
    if flow:=data.get("flow"):
        flow_check.write(flow,report/flow["id"])
        extra_records.append(f"[Scheduling experiment]({flow['id']}/experiment.md) · "
                             f"[Lessons]({flow['id']}/learnings.md)")
        entry += f"\n\n{flow['summary']} [Measurements](reports/experiments/{flow['id']}/experiment.md)."
    from .match_overview import markdown

    overview = markdown(data["matches_summary"]["rows"]) if data.get("matches_summary") else ""
    if u:=data.get("uniform_audit"):
        overview += ("\n\n**How can Qwen lose to a random bot?** "+u["note"]+
                     f" [Why all simulations chose a losing pass]({SITE}#randomPlay) · "
                     "[Replay and limits](reports/experiments/uniform-opponent/experiment.md)")
    from . import readme

    readme.render(data)
    update(ROOT/"README.md","checkpoint-results",overview)
    update(ROOT/"README.md","language-az",entry)
    # The README opens with the goal in plain language. Keep it once on each surface.
    update(ROOT/"README.md","status",study_text(data,goal=False))
    update(ROOT/"README.md","scores",comparison)
    methods = ["| System | Neural network | How it learns Go | Who chooses the move? | English reason? |",
               "|---|---|---|---|---|"]
    for row in data["methods"]:
        methods.append(f"| [{row['name']}]({row['link']}) | {row['network']} | {row['training']} | "
                       f"{row['choice']} | {row['reason']} |")
    update(ROOT/"README.md","methods","\n".join(methods))
    diagram = ""
    if data["runs"]:
        from .diagnostics import interpretation, pilot_comparison, pilot_row

        row = data["runs"][-1]
        diagram = (f"### Training diagnostics for [{row['id']}](reports/experiments/{row['id']}/experiment.md)\n\n"
                   f"{interpretation(row)} These checks alone cannot tell us whether the model plays better. "
                   f"[Verify the updates](docs/audit.md) · [Source data](results/runs/{row['id']}.json).\n\n"
                   "![Policy and value losses by update and mean reward and search diversity by block]"
                   "(docs/assets/training.png)")
        if original:=pilot_row(data):
            rid = original["id"]
            diagram += ("\n\n### What changed during the original post-trained pilot?\n\n"
                        +pilot_comparison(original)+
                        f" [Block averages](reports/experiments/{rid}/experiment.md#training-blocks) · "
                        "[Head-to-head results](reports/experiments/head-to-head/experiment.md)\n\n"
                        "![Original post-trained pilot losses, rewards and search coverage]"
                        f"(docs/assets/training-{rid}.png)")
    matches = [r for r in data["runs"] if r.get("paired")]
    if matches:
        from .match_report import note as pass_note

        last = matches[-1]
        rid = last["id"]
        match_summary = (f"### Paired matches for [{rid}](reports/experiments/{rid}/experiment.md#matched-evaluation)\n\n"
                         f"With search, {scores(last,'puct')}. Direct play, {scores(last,'direct')}. "
                         "These are percentages of available points against the tactical bot and UCT. "
                         "The image shows every opponent and the same opening position for the two endpoints. "
                         f"[Inspect the decisions]({SITE}#pairedMoves) · "
                         f"[Passes and game lengths](reports/experiments/{rid}/experiment.md#how-often-did-qwen-pass) · "
                         "[Verify the matches](docs/audit.md#paired-matches).\n\n"
                         f"![Before and after scores and the first move on the same board](docs/assets/match-{rid}.png)")
        pilot = next((r["paired"] for r in matches if r["paired"].get("passes")),None)
        if pilot and pilot is last["paired"]:
            match_summary += "\n\n"+pass_note(pilot)
        diagram = match_summary+"\n\n"+diagram
    # Only the development runs have the additional prediction trace for this intervention.
    diagnostics = [r["search_diagnostics"] for r in data["runs"] if r.get("search_diagnostics",{}).get("early")]
    insights = [f"[Primary language player]({az_report.LINK}) · {status}",
                f"[Written move scores and value]({az_report.link(numeric)}) · {n_status}"]
    insights.append(f"[Learning from pass outcomes]({az_report.link(arm)}) · {terminal_status}")
    for first in (data.get("az_first"),data.get("terminal_first"),data.get("numbers_first")):
        if first:
            insights.append(first["summary"]+f" [Evidence]({az_report.link(az_report.identity(first))}#first-block)")
    for language_row in (az,terminal,numbers):
        if not language_row:
            continue
        for stage in ("training","evaluation"):
            if stage in language_row:
                item = language_row[stage]
                label = az_report.identity(language_row)+" "+stage
                if item.get("reset_count"):
                    label += " (last process only)"
                insights.append(resources({"id":label,"resources":item["resources"]}))
    if opening:
        insights.append(opening["summary"]+f" [Observation]({az_opening.LINK})")
    if greedy:=data.get("greedy_language"):
        insights.append(greedy["summary"]+" "+greedy["check"]+f" [Observation]({az_greedy.URL})")
    if sample:=data.get("sampled_failure"):
        insights.append(sample["summary"]+" "+sample["check"]+
                        f" [Evidence]({GIT}/blob/main/reports/experiments/{sample['id']}/experiment.md)")
    if timing:=data.get("decode"):
        insights.append(timing["summary"]+f" [Measurement]({decode_report.LINK})")
    if compact:=data.get("compact_decode"):
        insights.append(compact["summary"]+
                        f" [Measurement]({GIT}/blob/main/reports/experiments/{compact['id']}/experiment.md)")
    if widths:=data.get("input_widths"):
        insights.append(widths+f" [Review]({GIT}/blob/main/reports/reviews/44-long-replay.md)")
    if progress:=data.get("scheduling"):
        insights.append(progress+f" [Schedule evidence]({GIT}/blob/main/results/checks/{az_report.SCHEDULE.name})")
    if pause:=data.get("first_pause"):
        insights.append(pause+f" [Pause evidence]({GIT}/blob/main/results/checks/{az_report.PAUSE.name})")
    if prior:=data.get("flow_prior"):
        insights.append(prior["summary"]+f" [Initial test]({GIT}/blob/main/reports/experiments/{prior['id']}/experiment.md)")
    if early:=data.get("early_passes"):
        insights.append(early["summary"]+f" [Paired explanations]({az_report.LINK})")
    if item:=data.get("late_passes"):
        insights.append(item["summary"]+f" [Decision replay]({GIT}/blob/main/reports/reviews/54-late-passes.md)")
    if flow:=data.get("flow"):
        insights.append(flow["summary"]+f" [Report]({GIT}/blob/main/reports/experiments/{flow['id']}/experiment.md)")
    if runtime:=data.get("partition"):
        insights.append(runtime["summary"]+
                        f" [Measurement]({GIT}/blob/main/reports/experiments/{runtime['id']}/experiment.md)")
    if stop:=data.get("stopped_language"):
        insights.append(stop["summary"]+f" [Stopped run]({GIT}/blob/main/reports/experiments/{stop['id']}/experiment.md)")
    if d:=data.get("decisions"):
        from .decision_report import INTRO, TITLE, short, write

        rid = d["run_id"]
        write(d,report/rid)
        body = (f"### {TITLE}\n\n{INTRO}\n\n"
                "![One immediate win by passing and one missed win, with the two boards and search statistics]"
                "(docs/assets/decisions.png)\n\n"+short(d)+
                f"\n\n[Exact board inputs and moves](reports/experiments/{rid}/decisions.md) · "
                f"[Explore both decisions]({SITE}#moveTrace) · [Verify the raw games](docs/audit.md#decisions)")
        from . import language_report as language

        body += "\n\n### "+language.TITLE+"\n\n"
        if chat:=data.get("language"):
            name = language.NAME_TEXT
            language.write(chat,report)
            link = f"experiments/{name}/experiment.md"
            body += (language.CAVEAT+"\n\n"+language.note(chat)+"\n\n"+language.examples(chat)+
                     f"\n\n[Every prompt and answer](reports/{link}) · [Compare adapters]({SITE}#languageProbe) · "
                     f"[Check the claims](reports/reviews/{name}.md)")
            insights.append(language.note(chat)+f" [Language probe]({link}).")
            extra_records.append(f"[Chat recommendations and legality checks]({name}/experiment.md).")
        else:
            body += language.PENDING+" [Protocol](reports/reviews/27-language-probe.md)."
            insights.append(language.PENDING+" [Language probe](reviews/27-language-probe.md).")
        update(ROOT/"README.md","decisions",body)
        insights.append(f"[How Qwen chose a move](experiments/{rid}/decisions.md) · "
                        "A winning pass and a missed win with the same trained weights.")
        extra_records.append(f"[Two self-play decisions and their exact alternatives]({rid}/decisions.md).")
    if matches and pilot:
        insights.append(pass_note(pilot)+" [Analysis protocol](reviews/10-development-values.md).")
    for d in diagnostics:
        rid = d["run_id"]
        insights.append(search_note(d)+f" [Positions and paired counts](experiments/{rid}/search.md).")
    if diagnostics:
        d = diagnostics[-1]
        rid = d["run_id"]
        diagram += ("\n\n### Did search try other moves?\n\n"+search_note(d)
                    +f" [All blocks and denominators](reports/experiments/{rid}/search.md) · "
                    f"[Replay the comparison](docs/audit.md#replay-a-search-without-loading-qwen)\n\n"
                    f"![Opening choices with and without the backed-up value](docs/assets/search-{rid}.png)")
    if u:=data.get("uniform_audit"):
        from .uniform_report import write as write_uniform

        write_uniform(u,report/"uniform-opponent")
        extra_records.append("[Against a random bot](uniform-opponent/experiment.md) · "
                             "[Lessons](uniform-opponent/learnings.md)")
        insights.append(u["note"]+" [Recorded choices](experiments/uniform-opponent/experiment.md) · "
                        "[Test of the search rule](reviews/50-uniform.md)")
        diagram = ("### Why did search keep passing?\n\n"+u["story"]+"\n\n"+u["check"]+
                   f" [Replay the alternatives]({SITE}#randomPlay) · [Calculation](reports/reviews/50-uniform.md)"
                   "\n\n![The immediate loss and both available captures](docs/assets/random-pass.png)\n\n"+
                   u["simulation"]["note"]+" [Why visit counts can still favor pass]"
                   "(reports/reviews/51-pass-decisions.md)\n\n"+diagram)
    if data.get("training_passes"):
        from .training_passes import note as pass_exposure
        from .training_passes import report as exposure_report

        d = data["training_passes"]
        rid = d["run_id"]
        save(report/rid/"training-passes.md",exposure_report(d))
        message = pass_exposure(d)
        insights.append(message+f" [Training targets](experiments/{rid}/training-passes.md).")
        diagram += (f"\n\n{message} [Each block and both colors](reports/experiments/{rid}/training-passes.md).")
    if data.get("values"):
        from .value_report import note as value_note
        from .value_report import pending
        from .value_report import report as value_report

        d = data["values"]
        rid = d["run_id"]
        save(report/rid/"values.md",value_report(d))
        if not any(r["id"]==rid for r in data["runs"]):
            text,lessons = pending(d)
            save(report/rid/"experiment.md",text)
            save(report/rid/"learnings.md",lessons)
            extra_records.append(f"[Development pilot in progress]({rid}/experiment.md) · "
                                 f"[Outcome predictions and second passes]({rid}/values.md).")
        message = value_note(d)
        insights.append(message+f" [Outcome and pass analysis](experiments/{rid}/values.md).")
        diagram += ("\n\n### Did the player notice when it could end the game and win?\n\n"+message+
                    f" [All blocks and examples](reports/experiments/{rid}/values.md) · "
                    f"[Inspect the position]({SITE}#valueReplay)\n\n"
                    "![Mean squared outcome errors on self-play moves and openings](docs/assets/values.png)")
    if data.get("draws"):
        from .draw_scores import note as draw_note
        from .draw_scores import report as draw_report

        d = data["draws"]
        update(REPORTS/"reviews"/"14-drawn-games.md","totals",draw_report(d))
        insights.append(draw_note(d)+" [What determined the tied scores](reviews/14-drawn-games.md).")
        diagram += ("\n\n### Why did these games tie?\n\n"+draw_note(d)+
                    f" [Score breakdown](reports/reviews/14-drawn-games.md) · [Examples]({SITE}#drawReplay)\n\n"
                    "![First examples of two ways the final score tied](docs/assets/draws.png)")
    if data.get("batches"):
        from .batch_report import note as batch_note
        from .batch_report import report as batch_report

        d = data["batches"]
        update(REPORTS/"reviews"/"13-batch-timing.md","batches",batch_report(d))
        insights.append(batch_note(d)+" [Batch size and legal moves](reviews/13-batch-timing.md).")
        diagram += ("\n\n### Did the same board receive the same scores?\n\n"+batch_note(d)+
                    " [Timing and numerical checks](reports/reviews/13-batch-timing.md).")
    if data.get("recovery"):
        from .recovery import report as recovery_report

        message = recovery_note(data["recovery"])
        update(REPORTS/"reviews"/"08-recovery.md","recovery",recovery_report(data["recovery"],history))
        insights.append(message+" [Restart analysis and time cost](reviews/08-recovery.md).")
        diagram += ("\n\n### Did the restarted training reproduce the original updates?\n\n"+message+
                    " [Recovery timeline and limitations](reports/reviews/08-recovery.md) · "
                    "[Reproduce the check](docs/audit.md#verify-the-development-restart)\n\n"
                    "![Differences in move scores and legal choices after resuming](docs/assets/recovery.png)")
    if data.get("fit"):
        from .fit_report import note as fit_note
        from .fit_report import write as fit_write

        fit_write(data["fit"],report/"fixed-batch")
        message = fit_note(data["fit"])
        extra_records.append(message+" [Positions and learning notes](fixed-batch/experiment.md).")
        insights.append(message+" [Fixed-batch diagnostic](experiments/fixed-batch/experiment.md).")
        diagram += ("\n\n### Can Qwen memorize a small sample?\n\n"+message+
                    " [Inputs and outputs](reports/experiments/fixed-batch/experiment.md) · "
                    "[Check the result](docs/audit.md#fixed-batch-diagnostic)\n\n"
                    "![Maximum policy and value errors from initialization to the final update](docs/assets/fit.png)")
    if "duel" in data:
        from .duel_report import write as write_pairs

        write_pairs(data["duel"],report/"head-to-head")
        extra_records.append("[Pilot against its initial checkpoint](head-to-head/experiment.md).")
        insights.append("[Checkpoint matches by opening, color and mode](experiments/head-to-head/experiment.md) · "
                        "[Interpretation](experiments/head-to-head/learnings.md).")
        from .first_moves import note as opening_note

        evidence = ""
        if rows:=data["duel"].get("first_moves"):
            evidence = (opening_note(rows)+" The opponents also swap. A single move cannot explain the outcome. "
                        "[All decisions](reports/experiments/head-to-head/experiment.md#black-on-the-same-board) · "
                        "[Reproduce](docs/audit.md#black-on-the-same-board)\n\n")
        diagram = ("### Trained Qwen against its own starting weights\n\n"
                   "Each column uses one opening in both colors with the same search budget on both sides. "
                   "The second pair of rows switches search off for both players. "
                   f"[Explore the final boards]({SITE}#headToHead) · "
                   "[Every result by color](reports/experiments/head-to-head/experiment.md) · "
                   "[Reproduce the check](docs/audit.md#head-to-head)\n\n"
                   "![Game outcomes for the trained player by color and mode](docs/assets/head-to-head.png)\n\n"
                   +evidence+diagram)
    if data.get("challenges"):
        from .challenge_report import report as paired_games

        records = data["challenges"]
        details = paired_games(records,report)
        latest = records[-1]
        insights.insert(0,details)
        extra_records.extend(f"[{r['label']} against its own start]({r['id']}/experiment.md)." for r in records)
        evidence = ""
        if rows:=latest.get("first_moves"):
            evidence = (opening_note(rows)+" A full game can take a different course after the opening. "
                        f"[See all decisions](reports/experiments/{latest['id']}/experiment.md"
                        "#black-on-the-same-board)\n\n")
        diagram = (details.replace("](experiments/","](reports/experiments/")+
                   f"\n\n[Explore the game pairs]({SITE}#headToHead) · "
                   "[Schedule and decision rule](reports/reviews/17-recovery-matches.md)\n\n"
                   f"![{latest['label']} against its starting weights](docs/assets/{latest['id']}.png)\n\n"
                   +evidence+diagram)
    if "duel" in data:
        from .captures import note as capture_note
        from .endings import note as ending_note

        pairs = (data["duel"],*data.get("challenges",()))
        base = next((r for r in pairs if r.get("key")=="base"),None)
        if base:
            diagram = ("**A missed way to win in the Base games.** "+ending_note(base)+
                       " [Which results change?](reports/experiments/"+base["id"]+
                       "/experiment.md#winning-second-passes)\n\n"+diagram)
        # Keep the first published case of each kind even after another match finishes.
        entries = []
        for key in ("win","loss"):
            for pair in pairs:
                if case:=pair.get("captures",{}).get("examples",{}).get(key):
                    label = pair.get("label","Post, original test")
                    folder = pair["id"] if pair.get("key") else "head-to-head"
                    entries.append(f"**{key.title()} · {label}.** "+capture_note(case)+
                                   f" [All opportunities](reports/experiments/{folder}/experiment.md#capture-decisions)")
                    break
        if entries:
            diagram += ("\n\n### Which captures did the trained player see?\n\n"+
                        "\n\n".join(entries)+f"\n\n[Try the other move on the board]({SITE}#captureReplay). "
                        "For each outcome we used the first qualifying series. In a win we selected the largest capture made. "
                        "In a loss we selected the largest capture available when none was taken. "
                        "The game score belongs only to the actual move sequence. "
                        "[How the examples were chosen](reports/reviews/26-captures.md).")
    update(ROOT/"README.md","diagnostics",diagram)
    active = history[-1]["id"] if (history and data.get("snapshot") and history[-1]["state"]=="in progress") else None
    sections = (main,run,*insights,timing_table(data["runs"]),pilot_table(data,active),
                runtime_table(data.get("runtime")))
    runs = "\n\n".join(filter(None,sections))
    if held:
        runs = runs.removeprefix(hold_note(held)+"\n\n")
    update(REPORTS/"runs.md","status",runs)
    compute = (resources(data["runs"][-1]) if data["runs"] else
               "Local GPU only. No cloud charge. Electricity cost requires a tariff.")
    if data["runs"] and (latest:=data["runs"][-1]).get("evaluation",{}):
        ev = latest["evaluation"]
        if "resources" in ev:
            compute += "\n\nEvaluation. "+resources({"id":latest["id"],"resources":ev["resources"]})
    insights.insert(0,f"The [primary setup]({GIT}/blob/main/reports/language-protocol.md) trains post-trained "
                    "Qwen with a reason before the two token distributions. It has no new Go output layers. "
                    "Earlier timings omit language generation and cannot predict its cost.")
    status = [main,compute,*insights]
    update(REPORTS/"progress.md","status","\n\n".join(status))
    update(REPORTS/"progress.md","history",history_text(history) if history else "No snapshots yet.")
    save(REPORTS/"comparisons.md",paired_report(data["assessment"]))
    save(REPORTS/"summary.md",f"""# Study summary

{main}

Post-trained Qwen starts with search-guided reinforcement learning. A rule engine supplies legal moves. Training fits the search visits and signed final outcomes. We evaluate with search first, then test direct play. Base starts independently. [Methods](standardized-methods-review.md) · [Order](amendments.md) · [Evidence](../results/study.json) · [Scripted check](../results/rehearsal.json)

{run}

{chr(10).join(insights)}

## Matched model comparisons in the earlier protocol

Mean changes are percentage points on the fixed tactical and classical MCTS panel. Each row aggregates only evaluated study seeds. [Protocol](preregistration.md) · [Matched effects and thresholds](comparisons.md) · [Raw records]({HUB})

{comparison}
""")
    save(report/"experiments.md",f"""# Experiment index

{main}

A game is a full alternating trajectory through two passes. An update fits one effective batch of positions. Points measure wins plus half the draws. A percentage point (pp) is the difference of two scores measured in percent. Search shows how the model plays with a lookahead budget. Direct play tests the learned policy alone. There is no unique ground-truth move. See the [glossary](../../docs/glossary.md), [training schedule](../runs.md), [thresholds](../preregistration.md) and [lessons](learnings.md).

{run_table(data,True)}{''.join(chr(10)*2+row for row in extra_records)}

## Model families and completion

{comparison}

The initial protocol schedules {c['evaluation_games']:,} study games before reuse. Model-free tests or pilot matches never fill these rows. [Data record](../../results/study.json)
""")
    for row in data["runs"]:
        experiment(row,row["id"]==data.get("values",{}).get("run_id"))
    links = "\n".join(f"- [{r['id']}]({r['id']}/learnings.md) · {r['kind']}" for r in data["runs"])
    lessons = [i.replace("](experiments/","](").replace("](reviews/","](../reviews/") for i in insights]
    update(report/"learnings.md","runs","\n\n".join([*lessons,links]) or "No model observations yet.")


def build():
    """Rebuild from checked-in evidence and cached tokenizers without loading model weights."""
    records = sorted((read_json(x) for x in (RESULTS/"runs").glob("*.json")),
                     key=lambda r:r.get("evaluation",r["training"])["completed_at"])
    data = collect(records)
    from . import decision_examples
    from .training_passes import FILE, check

    if decision_examples.FILE.exists():
        from .decision_report import explain

        raw = read_json(decision_examples.FILE)
        rows = decision_examples.check(raw)
        data["decisions"] = {"run_id":raw["run_id"],"trials":raw["trials"],"eligible":raw["eligible"],
                             "rows":[dict(r,why=explain(r,raw["trials"])) for r in rows]}

    if FILE.exists():
        data["training_passes"] = read_json(FILE)
        check(data["training_passes"])
    values = RESULTS/"checks"/"pilot-values.json"
    if values.exists():
        from .value_report import check as check_values

        data["values"] = read_json(values)
        check_values(data["values"],next((r for r in data["runs"] if r["id"]==data["values"]["run_id"]),None))
    draws = RESULTS/"checks"/"pilot-draws.json"
    if draws.exists():
        from .draw_scores import check as check_draws

        data["draws"] = read_json(draws)
        check_draws(data["draws"],data["values"])
    batches = RESULTS/"checks"/"pilot-batches.json"
    if batches.exists():
        from .actor_batches import check as check_batches

        data["batches"] = read_json(batches)
        check_batches(data["batches"],data["values"])
    if SUMMARY.exists():
        data["recovery"] = read_json(SUMMARY)
        check_recovery(data["recovery"])
        d = data["recovery"]
        for row in data["runs"]:
            if row["id"]==d["run_id"]:
                block = row["blocks"][d["block"]-1]
                if not row["restarts"] or block["raw_sha256"]!=d["raw_sha256"]:
                    raise ValueError("Recovery timeline disagrees with training record")
    runtime = RESULTS/"runtime.json"
    if runtime.exists():
        data["runtime"] = read_json(runtime)
        if not any(r["kind"]=="timing" and r["id"]==data["runtime"]["run_id"] and
                   r["size"]==data["runtime"]["size"] for r in data["runs"]):
            raise ValueError("Missing timing evidence for the inference check")
    history = read_json(HISTORY) if HISTORY.exists() else []
    # Hide the old in-progress label as soon as its phase has been independently verified.
    if history:
        last = history[-1]
        closed = any(r["id"]==last["id"] and (last["phase"]=="training" or r["evaluation"])
                     for r in data["runs"])
        if not closed:
            data["snapshot"] = status_text(last)
    # The manuscript date is the latest dated evidence, including reviewed operational snapshots.
    # Preserve the completion timestamp as a separate field for all claims about finished runs.
    data["as_of"] = max(data["at"],history[-1]["at"]) if history else data["at"]
    fixed = RESULTS/"checks"/"fixed-batch.json"
    if fixed.exists():
        from .fit_report import compact

        observed = read_json(fixed)
        if not any(r["config"]["job"]["run_id"]==observed["source_run"] and r.get("evaluation")
                   and r["reload"]["exports"]["start"]==observed["start_sha256"] for r in records):
            raise ValueError("Missing pilot evidence for the diagnostic")
        data["fit"] = compact(observed)
        data["as_of"] = max(data["as_of"],observed["at"])
    duel = RESULTS/"checks"/"head-to-head.json"
    if duel.exists():
        from .duel_report import compact as check_pairs
        from .head_to_head import source

        spec,weights,_ = source()
        data["duel"] = check_pairs(read_json(duel),spec,weights)
        from .diagnostics import pilot_row

        if pilot:=pilot_row(data):
            record = next(r for r in records if r["training"]["run_id"]==pilot["id"])
            data["pilot_example"] = {"kind":pilot["kind"],"label":pilot["id"],**frames(record["example"])}
        data["as_of"] = max(data["as_of"],data["duel"]["at"])
        if history and history[-1]["id"]==data["duel"]["id"]:
            data.pop("snapshot",None)
    from .challenges import completed

    if pairs:=completed():
        data["challenges"] = pairs
        data["as_of"] = max(data["as_of"],pairs[-1]["at"])
        if history and history[-1]["id"]==pairs[-1]["id"]:
            data.pop("snapshot",None)
    if "duel" in data:
        from .captures import describe as capture_report
        from .endings import summarize as endings
        from .first_moves import FOLDER, describe

        for pair in (data["duel"],*data.get("challenges",())):
            pair["endings"] = endings(pair)
            path = FOLDER/(pair["id"]+".json")
            if path.exists():
                roots = read_json(path)
                pair["first_moves"] = describe(pair,roots)
                if "captures" in roots:
                    pair["captures"] = capture_report(pair,roots["captures"])
    from . import language_probe, language_report
    from .verbal import compare

    data["methods"] = compare()
    if language_probe.FILE.exists():
        raw = read_json(language_probe.FILE)
        data["language"] = language_report.compact(raw)
        data["as_of"] = max(data["as_of"],raw["completed"])
    if az_interrupted.FILE.exists():
        record = read_json(az_interrupted.FILE)
        data["stopped_language"] = az_interrupted.describe(record)
        data["as_of"] = max(data["as_of"],record["paused"])
        if history and history[-1]["id"]==record["id"]:
            data.pop("snapshot",None)
    for run,key in az_report.PLAYERS.items():
        path = az_report.result_path(run)
        if not path.exists():
            continue
        row = read_json(path)
        if az_report.identity(row)!=run or not row["reload"]["matched"]:
            raise ValueError("Incorrect language experiment")
        data[key] = row
        stage = "evaluation" if "evaluation" in row else "training"
        data["as_of"] = max(data["as_of"],row[stage]["completed_at"])
        if history and history[-1]["id"].removesuffix("-evaluation")==run and (
                history[-1]["phase"]=="training" or stage=="evaluation"):
            data.pop("snapshot",None)
    if az_greedy.FILE.exists():
        data["greedy_language"] = az_greedy.greedy(read_json(az_greedy.FILE))
        data["as_of"] = max(data["as_of"],data["greedy_language"]["at"])
    if az_greedy.SAMPLED.exists():
        data["sampled_failure"] = az_greedy.sampled(read_json(az_greedy.SAMPLED))
        data["as_of"] = max(data["as_of"],data["sampled_failure"]["at"])
    if decode_report.FILE.exists():
        data["decode"] = decode_report.describe(read_json(decode_report.FILE))
        data["as_of"] = max(data["as_of"],data["decode"]["completed"])
    if decode_report.EXPANDED.exists():
        data["compact_decode"] = decode_report.describe(read_json(decode_report.EXPANDED))
        data["as_of"] = max(data["as_of"],data["compact_decode"]["completed"])
    from . import az_depth, az_first, az_late, az_width

    if az_late.PATH.exists():
        archive = read_json(az_late.PATH)
        data["late_passes"] = az_late.surface(archive)
        data["as_of"] = max(data["as_of"],*(x["at"] for x in archive["cases"]))

    for run,key in az_report.PLAYERS.items():
        if az_first.path(run).exists():
            first = az_first.surface(run,data.get(key))
            data[key+"_first"] = first
            data["as_of"] = max(data["as_of"],first["at"])
    if az_depth.PREFIX.exists():
        data["early_searches"] = az_depth.prefix_note(read_json(az_depth.PREFIX))
    if az_width.FILE.exists():
        data["input_widths"] = az_width.summary(read_json(az_width.FILE))
    if az_report.PAUSE.exists():
        data["first_pause"] = az_report.pause_note(read_json(az_report.PAUSE))
    if az_report.SCHEDULE.exists():
        from . import az_early

        boundary = read_json(az_report.SCHEDULE)
        data["scheduling"] = az_report.schedule_note(boundary)
        terminal = az_early.early(boundary)
        data["early_passes"] = {"games":terminal,"summary":az_early.summary(terminal)}
    if flow_check.RETEST.exists():
        data["flow_prior"] = flow_check.describe(read_json(flow_check.INITIAL))
    if flow_check.FILE.exists():
        data["flow"] = flow_check.describe(read_json(flow_check.FILE))
        data["as_of"] = max(data["as_of"],data["flow"]["completed"])
    if partition_report.FILE.exists():
        data["partition"] = partition_report.describe(read_json(partition_report.FILE))
        data["as_of"] = max(data["as_of"],data["partition"]["completed"])
    if az_opening.FILE.exists():
        raw = read_json(az_opening.FILE)
        data["language_opening"] = az_opening.verify(raw)
        data["as_of"] = max(data["as_of"],raw["at"])
    from . import az_restart, az_shared, az_terminal
    from .az_progress import cost_note, process_totals

    if az_shared.PROJECTED.exists():
        proposal = read_json(az_shared.PROJECTED)
        data["terminal_preview"] = {"summary":az_shared.note(proposal),"sample":proposal["sample"],
                                    "details":az_shared.detail(proposal["sample"]),
                                    "distinct":proposal["distinct"],"focused":proposal["focus"]["draws"]}

    for run,key in az_report.PLAYERS.items():
        tag = {"az":"primary_status","numbers":"numeric_status","terminal":"terminal_status"}[key]
        data[tag] = az_report.note(data.get(key),run)
        if key=="terminal" and not data.get(key) and (completed:=data.get("az",{}).get("evaluation")):
            data[tag] = ("Terminal replay qualified to run after the probability player missed a majority."
                         if az_terminal.needed(completed["panels"]) else
                         "Terminal replay was not triggered. The probability player won both panels.")
        if history and history[-1]["id"].removesuffix("-evaluation")==run and data.get("snapshot"):
            label = {"az":"Primary language","terminal":"Proven pass targets","numbers":"Numeric"}[key]
            snapshot = label+" experiment · "+status_text(history[-1],brief=True)
            data[tag] = data[tag]+" "+snapshot if data.get(key) else snapshot
        if key=="terminal" and data.get("terminal_preview"):
            data[tag] += " "+data["terminal_preview"]["summary"]
        interrupted = ()
        if run==az_report.NAME and az_restart.FILE.exists():
            restart = read_json(az_restart.FILE)
            interrupted = (restart["last_measure"],)
            data["restart"] = az_restart.note(restart)
            if az_restart.FOLLOWUP.exists():
                followup = read_json(az_restart.FOLLOWUP)
                interrupted += (followup["last_measure"],)
                data["restart"] += " "+az_restart.followup(followup)
            data[tag] += " "+data["restart"]
        if cumulative:=process_totals(history,run,interrupted=interrupted):
            data[key+"_meter"] = cumulative
            data[tag] += " "+cost_note(cumulative)
    if history and history[-1]["state"]=="postponed" and data.get("snapshot") and not data.get("az"):
        from .az_progress import postponement

        record = read_json(RESULTS/"checks"/"language-postponed.json")
        hold = postponement(history[-1],data["az_first"],record)
        data["postponement"] = hold
        data["as_of"] = max(data["as_of"],record["postponed_at"])
        # The site and README already lead with the summary. Keep the dated meter separate.
        for key in ("terminal_status","numeric_status"):
            data[key] = "Postponed. "+data[key]

    from . import az_compare, az_passes, match_overview, uniform_audit, uniform_report

    for key in az_report.PLAYERS.values():
        if data.get(key,{}).get("selfplay_comparison"):
            data[key+"_comparison"] = az_compare.notes(data[key])
        if ev:=data.get(key,{}).get("evaluation"):
            data[key+"_passes"] = az_passes.display(ev["panels"])

    data["matches_summary"] = {"fields":match_overview.FIELDS,"keys":match_overview.KEYS,
                               "description":match_overview.DESCRIPTION,"rows":match_overview.rows(data)}
    if uniform_audit.FILE.exists():
        source = next(r for r in records if r["training"]["run_id"]==uniform_audit.PILOT.run_id)
        u = uniform_audit.view(read_json(uniform_audit.FILE),source)
        data["uniform_audit"] = dict(u,note=uniform_report.note(u),story=uniform_report.story(u),
                                      check=uniform_report.check(u),rows=uniform_report.lines(u),
                                      simulation=uniform_report.simulation(read_json(uniform_audit.FILE)))
    from .review_evidence import render_review

    data["review"] = render_review()
    data["projection"] = projection(data)
    write_json(RESULTS/"study.json",data)
    write_json(DOCS/"data"/"study.json",data)
    from .paper import manuscript
    from .visuals import figures

    render_reports(data,history)
    figures(data,DOCS/"assets")
    manuscript(data,REPORTS/"paper.pdf",DOCS/"assets")
    return data
