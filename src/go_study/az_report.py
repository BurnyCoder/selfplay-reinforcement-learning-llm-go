"""One record for the primary player, separate from the original study matrix."""
from statistics import mean

from . import az_compare
from .az_passes import markdown as pass_table
from .registry import DESIGN, RESULTS, digest
from .verbal import CFG, DIGIT_RUN, NAME, TERMINAL_RUN, settings

EXPECTED = "The follow-up requires an evaluated probability player and the identical starting adapter"


def result_path(run):
    """Resolve only a registered language player, never a user-supplied path."""
    try:
        return RESULTS/"language"/(settings(run)["run"]+".json")
    except KeyError as exc:
        raise ValueError("Unknown language player") from exc


RESULT = result_path(NAME)


def match_start(sha):
    """Check at the first export, every restart and again at publication."""
    from .records import read_json

    primary = read_json(RESULT) if RESULT.is_file() else {}
    if not primary.get("evaluation") or primary["reload"]["exports"]["start"]!=sha:
        raise ValueError(EXPECTED)


GIT = "https://github.com/"+DESIGN["github"]
HUB = "https://huggingface.co/datasets/"+DESIGN["hub"]+"/tree/main/runs/"+NAME
LINK = GIT+"/blob/main/reports/experiments/"+NAME+"/experiment.md"
EVIDENCE = GIT+"/blob/main/results/language/"+NAME+".json"
PLAYERS = {NAME:"az",TERMINAL_RUN:"terminal",DIGIT_RUN:"numbers"}


def identity(row):
    """The examples, published raw directory and checkpoint must refer to the same player."""
    run = row.get("training",{}).get("run_id",NAME)
    job = row.get("config",{}).get("job",{})
    if run not in PLAYERS or job.get("run_id",run)!=run:
        raise ValueError("Mismatched language result")
    return run


def link(run):
    return LINK.replace(NAME,run)


PAUSE = RESULTS/"checks"/"language-pause.json"


def pause_note(r):
    """Distinguish repeated network requests, unique answers, real moves and AdamW updates."""
    cfg = r["config"]
    trials = cfg["trials"]
    if (r["id"]!=NAME or cfg["job"]["run_id"]!=NAME or r["updates"] or trials!=CFG["trials"]
            or len(r["games"])!=cfg["parallel"] or not r["lengths"]):
        raise ValueError("Unexpected pre-benchmark pause")
    moves = 0
    for g in r["games"]:
        for a,d in zip(g["moves"],g["decisions"],strict=True):
            if sum(d["visits"])!=trials or not d["visits"][a] or d["text"]["stop"]!="eos":
                raise ValueError("Incomplete decision in pause record")
            moves += 1
    lengths = r["lengths"]
    return (f"The first saved pause covered {moves:,} moves in {len(r['games'])} parallel games and "
            f"{moves*trials:,} simulations before any optimizer update. Across roots and leaves, "
            f"{len(lengths):,} distinct prompts elicited {sum(lengths):,} response tokens excluding end markers. "
            f"The longest answer was {max(lengths):,} tokens. These games continue from the saved moves.")


SCHEDULE = RESULTS/"checks"/"language-schedule.json"


def schedule_note(raw):
    """Measure live token draws per available game slot, a workload measure independent of NVML."""
    width,trials = raw["config"]["parallel"],raw["config"]["trials"]
    rows,games = raw["batches"],raw["games"]
    counts = [sum(len(g["moves"])>=i for g in games) for i in range(1,len(rows)+1)]
    if (len(games)!=width or counts!=[x["active"] for x in rows] or raw["updates"] or
            [x["ply"] for x in rows]!=list(range(1,len(rows)+1)) or
            sum(counts)!=sum(len(g["decisions"]) for g in games)):
        raise ValueError("Missing or repeated turn in the saved schedule")
    for g in games:
        for a,d in zip(g["moves"],g["decisions"],strict=True):
            if d["text"]["stop"]!="eos" or sum(d["visits"])!=trials or not d["visits"][a]:
                raise ValueError("Unfinished answer or missing search")
    groups = [group["tokens"] for r in rows for group in r["groups"]]
    if not groups or any(not 0<len(q)<=width or min(q)<0 for q in groups):
        raise ValueError("Inconsistent response lengths")
    tokens = sum(map(sum,groups))
    distinct = sum(map(len,groups))
    steps = sum(max(q)+1 for q in groups)
    fraction = (tokens+distinct)/(steps*width)
    return (f"Before changing the schedule, {sum(counts):,} moves used {trials*sum(counts):,} MCTS simulations "
            f"and {distinct:,} new responses with {tokens:,} tokens excluding end markers. "
            f"The longest response had {max(map(max,groups)):,} tokens. Counting each end marker as a draw, "
            f"the average batch used {fraction:.2%} of {width} game slots. Identical requests can share a reply. "
            "This measures the workload, independently of GPU utilization. No optimizer step had occurred.")


def names(row):
    """The verifier and publisher share an explicit allowlist. No logs or recovery files."""
    from .az_trace import MATCH, TRAIN

    yield from ("config.json","model.json","training.json","reload.json","updates.jsonl.zst")
    if "tree_replay" in row:
        yield TRAIN
    if "evaluation_trees" in row:
        yield MATCH
    for b in range(1,CFG["blocks"]+1):
        yield from (f"blocks/{b:02d}.jsonl.zst",f"blocks/{b:02d}.selection.json",f"timing-{b:02d}.json")
    if "evaluation" in row:
        yield from ("evaluation.json","start-reasons.json","final-reasons.json")
        for key in ("primary","repeat","uniform-start","uniform-final"):
            if key!="repeat" or key in row["evaluation"]["panels"]:
                yield key+".jsonl.zst"


def files(row,folder):
    """Check release bytes against the frozen manifest immediately before upload."""
    run = identity(row)
    if set(names(row))!=set(row["files"]):
        raise ValueError("Unexpected language release files")
    result = {}
    for name,expected in row["files"].items():
        path = folder/name
        if not path.resolve().is_relative_to(folder.resolve()) or path.is_symlink() or digest(path)!=expected:
            raise ValueError("Changed language release file")
        result["runs/"+run+"/"+name] = path
    return result


def note(row,run=NAME):
    """Show the actual training stage and the preregistered decision, including negative outcomes."""
    if not row:
        if run==TERMINAL_RUN:
            return ("Conditional training on proven pass outcomes · starts only after a failed searched "
                    "majority against the starting Qwen in either primary panel.")
        subject = "Numeric experiment" if run==DIGIT_RUN else "Primary language experiment"
        return subject+" · training and matched results pending."
    rows = row["observed"]["blocks"]
    subject = {NAME:"Qwen with token probabilities",DIGIT_RUN:"Qwen with written scores",
               TERMINAL_RUN:"Qwen with proven pass targets and a shared first block"}[identity(row)]
    text = (f"{subject} · {sum(b['games'] for b in rows):,} self-play games, "
            f"{sum(b['positions'] for b in rows):,} positions and {row['training']['updates']:,} LoRA updates.")
    if "evaluation" not in row:
        return text+" Equal-search matches and uniform-random comparisons pending."
    panels = row["evaluation"]["panels"]
    def won(r):
        return r["wins"]*2>r["games"]
    first = panels["primary"]["scores"]
    if won(first)!=("repeat" in panels):
        raise ValueError("Unjustified reserve decision")
    for key,label in (("primary","Final vs start"),("repeat","Reserved openings"),
                      ("uniform-start","Start vs uniform"),("uniform-final","Final vs uniform")):
        if key in panels:
            s = panels[key]["scores"]
            text += f" {label} {s['wins']}W / {s['draws']}D / {s['losses']}L."
    if not won(first):
        return text+" No majority. Reserve unused."
    return text+(" Two searched majorities on this trajectory." if won(panels["repeat"]["scores"])
                 else " No majority on the repeat.")


def verbatim(answer):
    """Preserve Qwen's Markdown line breaks inside a safe preformatted HTML block."""
    import re
    from html import escape

    def spaces(match):
        return "".join(f"&#{ord(c)};" for c in match.group())

    return re.sub(r"[ \t]+$",spaces,escape(answer,quote=False),flags=re.MULTILINE)


def example(x,full=False):
    """Quote the exact pre-search text. Keep the final score separate from the search choice."""
    result = {1:"win",0:"draw",-1:"loss"}[x["reward"]]
    prompt = "\n\n```text\n"+x["prompt"]+"\n```" if full else ""
    # Quote multiline generated text as data. It must not be interpreted as Markdown or HTML.
    reason = verbatim(x["reason"])
    if "digits" in x:
        scores = (f"Move digits A1 through J9, then pass `{x['digits'][:-1]}`. "
                  f"Outcome digit `{x['digits'][-1]}`")
    else:
        scores = "Win / draw / loss " + " / ".join(f"{p:.2%}" for p in x["wdl"])
    return (f"**Eventual {result} for the mover** · `{x['game']}`, turn {x['ply']}."+prompt+
            f"\n\nQwen before search\n\n<pre>{reason}</pre>\n\nFavorite move {x['favorite']}. {scores}" +
            f". Value {x['value']:+.3f}. Search chose `{x['token']}` ({x['action']}) with "
            f"{x['visits'][x['move']]}/{sum(x['visits'])} visits and {x['policy'][x['move']]:.2%} prior probability.")


def plots(row,prefix):
    """Use only the assets associated with this experiment and its completed phases."""
    from .az_plots import images

    alt = {"training":"Losses, signed replay rewards and visited moves",
           "examples":"Board, network favorite and move played by search",
           "shared":"Pass probabilities and mover values on identical self-play inputs",
           "match":"Paired wins, draws, losses and point rates with opening intervals"}
    return "\n\n".join(f"![{alt[name.split('-')[0]]} for {identity(row)}]({prefix}{name})" for name in images(row))


def brief(row,status=None):
    """Use the first available example of each outcome, irrespective of how well it reads."""
    text = "**"+(status or note(row))+"**"
    if row:
        run = identity(row)
        text += "\n\n"+plots(row,"docs/assets/")
        if row.get("selfplay_comparison"):
            text += "\n\n"+"\n\n".join(az_compare.notes(row))
        if "evaluation" in row:
            text += "\n\n"+pass_table(row["evaluation"]["panels"])
            text += f" [Details]({link(run)}#when-did-each-player-pass)"
        if examples:=row["observed"]["examples"]:
            text += "\n\n"+"\n\n".join(example(x) for x in examples.values())
            text += "\n\nFirst occupied position per mover result in the last self-play block. "
        else:
            text += "\n\nNo occupied positions occurred in the last block. "
        text += ("The result does not grade the reason or isolate the effect of this move. "
                 f"[Inputs and measurements]({link(run)}) · [Probabilities and visits]({EVIDENCE.replace(NAME,run)}) · "
                 f"[Adapters](https://huggingface.co/{settings(run)['model']})")
    return text


def card(row,revision):
    """Publish the exact label space, release identity and examples with the LoRA exports."""
    run = identity(row)
    protocol = {NAME:"language",DIGIT_RUN:"numeric",TERMINAL_RUN:"terminal"}[run]
    flag = {NAME:"",DIGIT_RUN:" --digits",TERMINAL_RUN:" --terminal"}[run]
    inputs = "\n\n".join(az_compare.notes(row)) if row.get("selfplay_comparison") else ""
    readout = ("Qwen writes one digit per move and one for the outcome. The legal move scores are "
               "normalized with softmax. Subtract four from the last digit and divide by four to obtain "
               "the value. The backward pass uses a biased straight-through gradient."
               if run==DIGIT_RUN else "Move tokens produce a legal policy. Win probability minus loss "
               "probability gives the value for the mover.")
    if run==TERMINAL_RUN:
        readout += (" The first block is shared with the probability experiment. During learning only, "
                    "we restrict the policy targets using exact pass results and oversample pass decisions "
                    "early. The new adapter generates fresh second-block games. Both players keep the same search.")
    examples = "\n\n".join(example(x,True) for x in row["observed"]["examples"].values())
    return f"""---
license: apache-2.0
base_model: {DESIGN["post"]["id"]}
datasets:
- {DESIGN["hub"]}
tags:
- go
- lora
- reinforcement-learning
---

# Qwen as the policy and value network for Go

{note(row)}

{inputs}

{pass_table(row["evaluation"]["panels"]) if "evaluation" in row else ""}

These are rank-{DESIGN["training"]["rank"]} LoRA tensors for [the pinned decoder](https://huggingface.co/{DESIGN["post"]["id"]}/tree/{CFG["revision"]}). The [custom loader]({GIT}/blob/{revision}/src/go_study/public_player.py) checks the selected export against its digest. After [setup]({GIT}/blob/{revision}/docs/reproduce.md) run `uv run --no-sync go-study play {run} --checkpoint final`. The other exports are `start` and `first`.

Qwen generates an English explanation until the end of its message, without a length limit. {readout} Root visits train the policy. Signed game results train the value. Search selects one move. Only the adapters learn, using [AdamW](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html). No expert or prose labels are used. Single-seed development evidence cannot establish strength across seeds or the truth of the generated text.

[Method]({GIT}/blob/{revision}/reports/{protocol}-protocol.md) · [Raw games]({HUB.replace(NAME,run)}) · [Results and example distributions]({GIT}/blob/{revision}/results/language/{run}.json)

To audit the release on CPU, run `uv run --no-sync go-study az verify --public{flag}` from [this revision]({GIT}/tree/{revision}). No Qwen weights from the original full decoder are needed. The [verification guide]({GIT}/blob/{revision}/docs/audit.md#primary-language-player) describes what can be reconstructed from the adapters and recorded model outputs.

## Recorded self-play

These are the first nonempty positions for each available mover outcome in the final block. These games were used for training.

{examples}
"""


def evaluation(ev):
    """Report points alongside the distinct outright-win decision rule."""
    text = ["## Paired matches","",("| Comparison | Games | Wins / draws / losses | Points as Black / White | "
            "Point rate and 95% interval | Removing overlapping pairs |"),
            "|---|---:|---|---|---|---|"]
    for key,panel in ev["panels"].items():
        s,r = panel["scores"],panel["sensitivity"]
        lo,hi = s["interval"]
        text.append(f"| {key} | {s['games']} | {s['wins']} / {s['draws']} / {s['losses']} | "
                    f"{s['black']:g} / {s['white']:g} | {s['points']/s['games']:.1%} [{lo:.1%}, {hi:.1%}] | "
                    f"{r['points']:g} points in {r['games']} games |")
    d = ev["difference"]
    lo,hi = d["interval"]
    text.extend(["",(f"Final minus start against uniform, in percentage points, {100*d['change']:+.2f} "
                 f"[{100*lo:+.2f}, {100*hi:+.2f}]. Intervals resample openings within depth, retaining both colors. "
                 "They describe these opening samples only. A draw earns half a point."),"",pass_table(ev["panels"])])
    from .az_passes import details
    text.extend(["",details(ev["panels"]),"","[Definitions and scope](../../reviews/51-pass-decisions.md)",
                 "","## Reason replacement"])
    for k,r in ev["reason_effect"].items():
        text.extend(["",(f"**{k}** · On {r['positions']} fixed Black positions, {r['changed_text']} visible explanations "
                     f"and {r['changed_tokens']} token sequences differed after removing the end marker. "
                     f"The top policy choice changed {r['changed_top']} times. Mean total variation "
                     f"distance was {r['mean_tv']:.5f} and mean absolute value shift was "
                     f"{r['mean_absolute_value_change']:.5f}.")])
    if shared := ev.get("shared"):
        text.extend(["","## Evaluation memory","",
                     (f"The players [share](../../reviews/45-evaluation-storage.md) {shared['tensors']:,} identical "
                      f"frozen tensors ({shared['bytes']/2**20:,.1f} MiB) and retain {shared['independent_lora']} "
                      "independent adapter tensors apiece. The shared size counts logical parameter bytes. "
                      "Peak device use includes loading both players before binding them.")])
    return "\n".join(text)


def write(row,folder,status=None,opening=None,early=None,*,run=NAME,first=None,late=None):
    """Use the same measurements for the experiment index, detailed record and lessons."""
    from .reports import resources, save

    links = ("[Protocol](../../language-protocol.md) · [Implementation check](../../reviews/30-alphazero.md) · "
             "[Settings](../../../protocol/language.toml)")
    lesson = ("An earlier player with two extra Go heads lost every searched game against its start "
              "in the [first comparison](../head-to-head/experiment.md). We therefore test a player "
              "using only the existing vocabulary. The [separate chat probe](../dev-language-probe-post-A-02/experiment.md) "
              "motivates recording the actual pre-search reason and all outcomes, including truncated answers.")
    if row and identity(row)!=run:
        raise ValueError("Wrong result for the experiment folder")
    title = "Qwen token probabilities"
    if run==TERMINAL_RUN:
        title = "Training on proven pass outcomes"
        links = ("[Protocol](../../terminal-protocol.md) · [Review](../../reviews/57-terminal-implementation.md) · "
                 "[Settings](../../../protocol/terminal.toml)")
        lesson = ("We test whether learning from provably bad and immediately winning passes helps against "
                  "the same starting Qwen. The first collection is shared. Only its incremental training "
                  "cost is charged here. After the first updates the new actor plays a separate second block. "
                  "No pass is banned. All evaluations use the unchanged search on both sides.")
    if run==DIGIT_RUN:
        title = "Written policy scores and value"
        links = ("[Protocol](../../numeric-protocol.md) · [Design review](../../reviews/42-numeric-design.md) · "
                 "[Settings](../../../protocol/numbers.toml)")
        lesson = ("We test whether scores written in the released vocabulary retain enough precision for search. "
                  "Tied ratings can hide strong legal choices. The hard digit enters search and the training loss. "
                  "Expected digits supply a biased gradient. Compare each final adapter with its own start. "
                  "The [other interface](../../language-protocol.md) uses different openings.")
    parts = [f"# {title} in AlphaZero self-play",links,status or note(row,run),
             ("Use the released post-trained decoder and a fresh adapter. Every self-play decision for both "
             "colors uses search. AdamW updates LoRA. The [design](../../language-protocol.md) fixes the update schedule, signs, "
             "batch floor, opening separation, decision rule and comparison with uniform legal play.")]
    if run==NAME and first:
        parts.append("[Retained moves, prompts and losses](../../reviews/language-evidence.md) · "
                     "[Archived CPU comparison](../../reviews/independent-readout.md) "
                     "(**Unverified** predictions in this audit, only the differences were saved) · [Loss and sampling checks]"
                     "(../../reviews/independent-architecture.md)")
    if run==TERMINAL_RUN:
        from . import az_shared
        from .records import read_json

        preview = read_json(az_shared.PROJECTED)
        summary = az_shared.note(preview)
        parts.extend(["## Before training",lesson,*([] if summary in parts[2] else [summary]),
                      az_shared.detail(preview["sample"]),
                      "[CPU replay](../../../results/checks/terminal-projection.json)"])
        if row:
            for block,counts in row["terminal_replay"].items():
                parts.append(f"**Actual training pool for block {block}** · "+az_shared.detail(counts))
    if first:
        from . import az_first
        from .az_depth import report as searches
        from .az_diagnostics import table

        parts.extend(["## First block",az_first.summary(first),first.get("timing") or az_first.time_note(first),
                      (f"[Data](../../../results/checks/{az_first.path(run).name}) · "
                       "[Independent review](../../reviews/49-long-learner.md)")])
        if not row:
            parts.extend([f"![Training](../../../docs/assets/training-{run}.png)",training_table(first),
                          table(first["observed"]["blocks"]),searches(first)])
            if run==DIGIT_RUN:
                parts.append(rating_table(first["observed"]["blocks"]))
        lesson += "\n\nFirst block · "+az_first.summary(first)+" [Evidence](experiment.md#first-block)"
        if run==NAME:
            parts.extend(["### Starting player on consecutive turns",az_first.occupied(first),
                          f"![Consecutive turns](../../../docs/assets/first-{run}.png)"])
            parts.extend(example(first["observed"]["examples"][k],True) for k in ("1","-1"))
            lesson += "\n\n"+az_first.occupied(first)
    if opening:
        from .az_opening import markdown
        parts.append(markdown(opening))
    if run==NAME and PAUSE.exists():
        from .records import read_json

        parts.append(pause_note(read_json(PAUSE))+f" [Evidence](../../../results/checks/{PAUSE.name})")
    if run==NAME and SCHEDULE.exists():
        from .records import read_json

        record = read_json(SCHEDULE)
        parts.append(schedule_note(record)+f" [Boundary](../../../results/checks/{SCHEDULE.name}) · "
                     "[Schedule review](../../reviews/39-continuous-search.md)")
        parts.append("Process through the second pause. "+resources(record))
    if run==NAME:
        from . import az_width
        from .records import read_json

        if az_width.FILE.exists():
            parts.append("## Long explanations and training memory")
            parts.append(az_width.summary(read_json(az_width.FILE))+
                         " [Input lengths](../../../results/checks/language-accumulation.json) · "
                         "[Gradient check](../../reviews/44-long-replay.md)")
    if run==NAME:
        from . import az_depth, az_restart
        from .records import read_json

        if az_restart.FILE.exists():
            resume = read_json(az_restart.FILE)
            parts.extend(["## Resuming the second block",az_restart.note(resume),az_restart.detail(resume),
                          ("[Paired searches](../../../results/checks/language-resume.json) · "
                           "[Review](../../reviews/56-language-resume.md)")])
            lesson += "\n\n"+az_restart.note(resume)
            if az_restart.FOLLOWUP.exists():
                parts.append(az_restart.followup(read_json(az_restart.FOLLOWUP))+
                             " [Later worker](../../../results/checks/language-replay.json)")
        if az_depth.PREFIX.exists():
            parts.append(az_depth.prefix_note(read_json(az_depth.PREFIX))+
                         " [Early searches](../../../results/checks/language-search-prefix.json) · "
                         "[Reconstruction](../../reviews/48-search-replay.md)")
    if early:
        from .az_early import markdown as paired_passes

        parts.append(paired_passes(early["games"],full=True))
    if late:
        from . import az_late

        parts.append(az_late.markdown(late,full=True))
        lesson += "\n\n"+late["summary"]+" [Decision check](../../reviews/54-late-passes.md)"
    if row:
        from .az_depth import report as searches
        from .az_diagnostics import table

        trace = row["audit"]["replay"]
        errors = trace["maximum_error"]
        parts.extend([(f"[Frozen record]({EVIDENCE.replace(NAME,run)}) · [Raw data]({HUB.replace(NAME,run)}) · "
                      f"[Weights](https://huggingface.co/{settings(run)['model']})"),
                      (f"Retained training took {row['training']['seconds']/60:.2f} minutes. "
                      f"The independent CPU loss replay used {trace['examples']:,} examples over "
                      f"{trace['steps']} updates. Maximum absolute error {max(errors.values()):.3g} over policy, "
                      "value and summed losses."),
                      "## Training",plots(row,"../../../docs/assets/"),training_table(row),
                      table(row["observed"]["blocks"])])
        if run==DIGIT_RUN:
            parts.append(rating_table(row["observed"]["blocks"]))
        if "tree_replay" in row:
            parts.append(searches(row))
        if row.get("selfplay_comparison"):
            parts.append(az_compare.report(row))
            lesson += "\n\n"+"\n\n".join(az_compare.notes(row))
        for k in ("training","evaluation"):
            if k in row:
                if k=="evaluation":
                    parts.append(evaluation(row[k]))
                if k=="training" and row[k].get("reset_count"):
                    parts.append("Resource readings cover only the last process. Retained time includes saved earlier work.")
                parts.append(resources({"id":run+" "+k,"resources":row[k]["resources"]}))
        rows = row["observed"]["blocks"]
        lesson += (f"\n\n{sum(r['empty'] for r in rows):,} of {sum(r['positions'] for r in rows):,} "
                   "root responses were empty. Every response includes the natural stop token. A win alone cannot "
                   "show that an explanation was correct. [See the examples](experiment.md#examples).")
        parts.extend(["## Examples","First nonempty position per mover outcome from the last block."])
        parts.extend(example(x,True) for x in row["observed"]["examples"].values())
    save(folder/"experiment.md","\n\n".join(parts))
    save(folder/"learnings.md","# What the language experiment tests\n\n"+(status or note(row,run))+"\n\n"+lesson+"\n\n"+links)


def rating_table(rows):
    """Show all registered digit diagnostics computed from complete played positions."""
    out = ["### Written scores on legal moves","",
           "| Block | Distinct | All equal | Top rating tied | Top visits tied | Mean gap, moves / result | Outcome counts 0 to 8 |",
           "|---:|---:|---:|---:|---:|---|---|"]
    for row in rows:
        a = row["ratings"]
        counts = " / ".join(map(str,a["values"]))
        out.append(f"| {row['block']} | {a['distinct']:.2f} | {a['constant']:.1%} | {a['rating_ties']:.1%} | "
                   f"{a['visit_ties']:.1%} | {a['action_distance']:.3f} / {a['value_distance']:.3f} | {counts} |")
    out.extend(["",("Each root counts once. Distinct is the mean number of different ratings on legal moves "
                "including pass. A tie means at least two actions shared the maximum. Gap is absolute distance "
                "from the expected digit, averaged over legal moves within each position or measured on the "
                "outcome digit, in units of one digit. Outcome counts are raw totals.")])
    return "\n".join(out)


def training_table(row):
    """Summarize every block, with separate data losses and move diversity."""
    lines = [("| Block | Games | Positions | Black / draw / White | Passes | Mean prior on pass | Visited moves "
             "| Reasons / mean tokens | Policy loss | Value MSE |"),
             "|---:|---:|---:|---|---:|---:|---:|---|---:|---:|"]
    for x in row["observed"]["blocks"]:
        metrics = [m for m in row["training"]["metrics"] if m["block"]==x["block"]]
        lines.append(f"| {x['block']} | {x['games']} | {x['positions']:,} | {x['black']} / {x['draw']} / "
                     f"{x['white']} | {x['passes']} | {x['pass_probability']:.2%} | {x['distinct']:.2f} | "
                     f"{x['distinct_reasons']} / {x['mean_length']:.1f} | {mean(m['policy'] for m in metrics):.4f} | "
                     f"{mean(m['value_mse'] for m in metrics):.4f} |")
    return "\n".join(lines)+"\n\nToken means exclude the end marker. Reasons count distinct texts. Visited moves is a mean per root."
