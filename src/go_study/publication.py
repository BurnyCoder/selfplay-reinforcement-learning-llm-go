"""Idempotent, allowlisted public transfers and signed-out checks of GitHub Pages and Hub objects.

See https://huggingface.co/docs/huggingface_hub/en/guides/upload and
https://docs.github.com/en/rest/pages/pages . No checkpoint file enters the code repository.
"""
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from itertools import batched
from pathlib import PurePosixPath

from huggingface_hub import CommitOperationAdd, HfApi

from . import az_report
from .encoding import snapshot
from .records import now, read_json, write_json
from .registry import DATA, DESIGN, LOCAL, RESULTS, ROOT, digest
from .reports import COLLECTION, GIT, HUB, SITE, scores, study_text

TYPES = {"src":{".py",".cpp"},"tests":{".py"},"protocol":{".py",".csv",".toml",".cfg"},
         "reports":{".pdf",".md"},"docs":{".html",".css",".js",".svg",".png",".gif",".md",".json"},
         "results":{".json",".md"}}


def allowed(name):
    """Only tracked publication formats. Reject arbitrary local files even under results."""
    path = PurePosixPath(name)
    if ("\\" in name or path.is_absolute() or any(p.startswith(".") for p in path.parts)
            or name.startswith("results/local/") or ".." in path.parts):
        return False
    if name in ("README.md","pyproject.toml","uv.lock","AGENTS.md","docs/assets/draw.webm",
                "src/go_study/hu_mcts.LICENSE","src/go_study/qwen.LICENSE"):
        return True
    return bool(path.parts and path.suffix in TYPES.get(path.parts[0],set()))


def blob_id(data):
    """Git's content identifier for a regular object, used only to compare remote file bytes."""
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data,usedforsecurity=False).hexdigest()


def matches_file(record,source):
    """Require the exact size and content digest for ordinary and large-file objects."""
    if record is None:
        return False
    size = len(source) if isinstance(source,bytes) else source.stat().st_size
    if record.size!=size:
        return False
    if record.lfs:
        sha = hashlib.sha256(source).hexdigest() if isinstance(source,bytes) else digest(source)
        return record.lfs.sha256==sha
    return record.blob_id==blob_id(source if isinstance(source,bytes) else source.read_bytes())


def pending(api,repo,kind,files,revision=None):
    """The Hub paths endpoint is bounded. Ask for small chunks and map by exact full path."""
    found = {}
    for chunk in batched(files,50):
        entries = api.get_paths_info(repo,paths=list(chunk),repo_type=kind,revision=revision)
        found.update({entry.path:entry for entry in entries})
    return [k for k,v in files.items() if not matches_file(found.get(k),v)]


def transfer(api,anonymous,repo,kind,files,message):
    """A retry finds completed objects by digest. Never trust a partially written local marker."""
    old = api.repo_info(repo,repo_type=kind)
    if old.private:
        raise RuntimeError("The destination is private")
    todo = pending(api,repo,kind,files,old.sha)
    for group in batched(todo,100):
        operations = [CommitOperationAdd(path_in_repo=name,path_or_fileobj=files[name]) for name in group]
        print(now(),"Uploading",len(operations),"verified files to",repo,flush=True)
        api.create_commit(repo_id=repo,repo_type=kind,operations=operations,commit_message=message)
    rev = api.repo_info(repo,repo_type=kind).sha
    public = anonymous.repo_info(repo,repo_type=kind,revision=rev)
    if public.private or public.sha!=rev:
        raise RuntimeError("Could not verify anonymous access")
    missing = pending(anonymous,repo,kind,files,rev)
    if missing:
        raise RuntimeError(f"Unverified objects {missing}")
    return rev


def git(*args):
    return subprocess.check_output(["git",*args],text=True,cwd=ROOT).strip()


def gh(path):
    return json.loads(subprocess.check_output(["gh","api","repos/"+DESIGN["github"]+path],cwd=ROOT))


def check_web(revision):
    """Check public access with no login and wait for the deployment containing this exact revision."""
    if gh("")["private"] or gh("/commits/main")["sha"]!=revision:
        raise ValueError("Current code is not public on the expected branch")
    for _ in range(60):
        build = gh("/pages/builds/latest")
        if build.get("commit")==revision and build["status"]=="built":
            break
        if build.get("commit")==revision and build["status"]=="errored":
            raise RuntimeError(build["error"])
        print(now(),"Waiting for GitHub Pages",build.get("status"),flush=True)
        time.sleep(8)
    else:
        raise RuntimeError("Pages revision pending")
    raw = f"https://raw.githubusercontent.com/{DESIGN['github']}/{revision}/"
    for source,path in [(raw,"README.md"),(raw,"reports/paper.pdf"),(SITE,"index.html"),(SITE,"data/study.json")]:
        local = ROOT/path if source==raw else ROOT/"docs"/path
        for attempt in range(6):
            try:
                request = urllib.request.Request(source+path+"?v="+revision,headers={"Cache-Control":"no-cache"})
                with urllib.request.urlopen(request,timeout=45) as stream:
                    if stream.read()==local.read_bytes():
                        break
            except OSError:
                if attempt==5:
                    raise
            time.sleep(4)
        else:
            raise RuntimeError(f"Stale public file {path}")
    return build["commit"]


def sensitive(text):
    """Match complete key headers, including common prefixes, without flagging the checker source."""
    return bool(re.search(r"(?:hf_|ghp_|github_pat_)[a-zA-Z0-9_]{28,}|-{5}BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-{5}",text))


def project_files():
    """Mirror an explicit set of tracked source paths. Recheck even the public text for accidental secrets."""
    result = {}
    for name in git("ls-files").splitlines():
        if not allowed(name):
            continue
        file = ROOT/name
        if file.is_symlink() or not file.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Linked publication input")
        if file.suffix not in {".pdf",".png",".gif",".webm"}:
            text = file.read_text(encoding="utf-8")
            if sensitive(text):
                raise ValueError(f"Possible credential in {name}")
        result["project/"+name] = file
    for name in ("README.md","reports/paper.pdf","results/study.json","docs/index.html"):
        if "project/"+name not in result:
            raise ValueError(f"Missing publication input {name}")
    return result


def pilot_files(d):
    """Expose a verified prefix, independent of how far the active worker has since progressed."""
    from .value_check import PILOT

    if d["run_id"]!=PILOT.run_id or not 1<=len(d["blocks"])<=DESIGN["training"]["blocks"]:
        raise ValueError("Invalid pilot prefix")
    folder = LOCAL/PILOT.run_id
    metadata = {"config.json"}
    hashes = {}
    for i,b in enumerate(d["blocks"],1):
        if b["block"]!=i:
            raise ValueError("Unexpected pilot block number")
        hashes[f"blocks/{i:02d}.jsonl.zst"] = b["sha256"]
        metadata.update({f"blocks/{i:02d}.selection.json",f"timing-{i:02d}.json"})
    if set(d["metadata"])!=metadata:
        raise ValueError("Unexpected pilot metadata list")
    files = {}
    for name,sha in (hashes|d["metadata"]).items():
        file = folder/name
        if (file.is_symlink() or not file.resolve().is_relative_to(folder.resolve())
                or digest(file)!=sha):
            raise ValueError("Pilot file path or digest changed")
        files[f"runs/{PILOT.run_id}/{name}"] = file
    return files


def batch_files(data):
    """Expose the single replayed sequence, leaving all source journals private."""
    from .actor_batches import TRACE, check

    d = data["batches"]
    check(d,data["values"])
    folder = LOCAL/d["run_id"]
    path = folder/TRACE
    if path.is_symlink() or not path.resolve().is_relative_to(LOCAL.resolve()) or digest(path)!=d["sha256"]:
        raise ValueError("Actor trace changed since verification")
    return {f"runs/{d['run_id']}/{TRACE}":path}


def challenge_files(rows,run,root=LOCAL):
    """Export only audited comparisons belonging to this release's source run."""
    files = {}
    for d in rows:
        if d["source"]!=run:
            continue
        name = d["archive"]
        path = root/run/name
        if (name!=d["id"]+".jsonl.zst" or path.name!=name or path.is_symlink()
                or not path.resolve().is_relative_to(root.resolve()) or digest(path)!=d["sha256"]):
            raise ValueError("Invalid checkpoint comparison archive")
        files[f"runs/{run}/{name}"] = path
    return files


def raw_files(run):
    """No logs or recovery files. Recursively importing the entire work directory is forbidden."""
    folder = LOCAL/run
    if run in az_report.PLAYERS:
        return az_report.files(read_json(az_report.result_path(run)),folder)
    record = read_json(RESULTS/"runs"/(run+".json"))
    include = {k+".json" for k in ("config","model","training","reload")}
    for row in record["training"]["blocks"]:
        label = f"{row['block']:02d}"
        raw,selection = f"blocks/{label}.jsonl.zst",f"blocks/{label}.selection.json"
        if digest(folder/raw)!=row["raw_sha256"] or digest(folder/selection)!=row["selection_sha256"]:
            raise ValueError("Raw files changed since freeze")
        include.update({raw,selection,"timing-"+label+".json"})
    if digest(folder/"updates.jsonl.zst")!=record["audit"]["replay"]["sha256"]:
        raise ValueError("Update trace changed since verification")
    include.add("updates.jsonl.zst")
    comparison = RESULTS/"checks"/"pilot-recovery.json"
    if comparison.exists() and read_json(comparison)["run_id"]==run:
        from .recovery import DISCARDED, verify

        # A checked, reduced trace of uncommitted updates stays separate from the retained data.
        verify(folder)
        include.add(DISCARDED)
    # The optional match archive has its own schedule and stays out of the endpoint scores.
    duel = RESULTS/"checks"/"head-to-head.json"
    if duel.exists() and (item:=read_json(duel))["source"]==run:
        from .head_to_head import ARCHIVE

        path = folder/ARCHIVE
        if path.is_symlink() or not path.resolve().is_relative_to(LOCAL.resolve()) or digest(path)!=item["sha256"]:
            raise ValueError("Changed head-to-head archive")
        include.add(ARCHIVE)
    # Only the reduced, replayed opening trace is public. Do not copy the journal.
    summary = RESULTS/"search"/f"{run}.json"
    if summary.exists() and (observed:=read_json(summary)).get("early"):
        from .opening_search import FILENAME

        if observed["run_id"]!=run or digest(folder/FILENAME)!=observed["early"]["sha256"]:
            raise ValueError("Opening trace differs from the verified replay")
        include.add(FILENAME)
    for key in ("teacher","calibration","evaluation"):
        if key in record:
            include.add(key+".json")
    if "evaluation" in record:
        if digest(folder/"matches.jsonl.zst")!=record["evaluation"]["matches_sha256"]:
            raise ValueError("Match file changed")
        include.add("matches.jsonl.zst")
    return {f"runs/{run}/{name}":folder/name for name in sorted(include)}


def decision_link(data,revision):
    """Distinguish pilot training-time examples from all held-out match scores."""
    if d:=data.get("decisions"):
        return (f"[How the post-trained pilot found a win and missed another]({GIT}/blob/{revision}/"
                f"reports/experiments/{d['run_id']}/decisions.md) · [Interactive boards]({SITE}#moveTrace). "
                "The original player starts with random Go heads on released Qwen weights. It generates "
                "no words when it plays. In the "
                f"[primary experiment]({GIT}/blob/{revision}/reports/language-protocol.md), the prompt requests an English "
                "explanation. After the reply, token scores supply the policy and value for search. MCTS selects one move. "
                "LoRA learns from visits and game results. Test both initial and trained players against uniform "
                "random play and compare them head to head with equal search. "
                + (f"[Independent chat answers on these positions]({SITE}#languageProbe). "+data["language"]["note"]
                   if data.get("language") else f"[Plan for the independent language probe]({GIT}/blob/{revision}/"
                   "reports/reviews/27-language-probe.md)."))
    return ""


def dataset_card(data,revision):
    """Keep the prospective CSV viewer distinct from completed compressed games."""
    analysis = ""
    if d:=data.get("values"):
        from .value_report import note

        run = d["run_id"]
        analysis = (f"[Pilot self-play through block {len(d['blocks'])}]({HUB}/tree/main/runs/{run}) · "
                    f"[Recompute the evidence]({GIT}/blob/{revision}/docs/audit.md"
                    "#outcome-predictions-and-second-passes)\n\n"+note(d))
        if not any(r["id"]==run for r in data["runs"]):
            analysis += (" These are completed blocks of an ongoing pilot. The weights, update trace and "
                         "evaluation games for this pilot are pending.")
    if late:=data.get("late_passes"):
        analysis += (f"\n\n{late['summary']} [Three searches and full answers]({SITE}#latePasses) · "
                     f"[Independent checks]({GIT}/blob/{revision}/reports/reviews/54-late-passes.md).")
    if games:=data.get("early_passes"):
        analysis += (f"\n\n{games['summary']} [Both players’ English answers and boards]({SITE}#passExamples) · "
                     f"[Raw positions and visits]({GIT}/blob/{revision}/results/checks/language-schedule.json).")
    if data.get("draws"):
        from .draw_scores import note as draw_note

        analysis += (f"\n\n{draw_note(data['draws'])} [Scoring and examples]({GIT}/blob/{revision}/"
                     "reports/reviews/14-drawn-games.md).")
    if data.get("batches"):
        analysis += (f"\n\n[Repeated predictions and legal moves]({GIT}/blob/{revision}/reports/reviews/"
                     "13-batch-timing.md) includes a CPU replay of the archived pilot searches.")
    return f"""---
pretty_name: Qwen Go self-play study
language:
- en
tags:
- reinforcement-learning
- go
- mcts
configs:
- config_name: scheduled_runs
  data_files:
  - split: train
    path: project/protocol/jobs.csv
---
# Can Qwen learn Go by playing itself?

{study_text(data)}

{decision_link(data,revision)}

[How to read the timing scenarios]({GIT}/blob/{revision}/docs/audit.md#time-and-resource-estimates) · [Dated progress and compute]({GIT}/blob/{revision}/reports/progress.md)

The viewer displays the **prospective job register**. Its train split contains assignments, not evidence that any job has finished. The scripted replay uses no model. See [verified results]({GIT}/blob/{revision}/results/study.json) and [the interactive site]({SITE}).

The [language match protocol]({GIT}/blob/{revision}/reports/language-protocol.md#question-and-decision) requires an outright majority, then another on reserved openings. Only a first majority triggers the repeat. A failure at either stage prioritizes [training with verified pass outcomes]({GIT}/blob/{revision}/reports/terminal-protocol.md) using the same initial export and unchanged search for both players in the match.

{data.get("terminal_status","")}

Language matches use search on both sides when comparing trained and starting checkpoints. Against uniform random play, only Qwen searches. After the corresponding release, run `uv run --no-sync go-study az verify --public` for the probability player, append `--terminal` for the conditional pass experiment or `--digits` for the numeric version. The [CPU verifier]({GIT}/blob/{revision}/docs/audit.md#primary-language-player) uses `training-search.jsonl.zst` and, after evaluation, `evaluation-search.jsonl.zst` to replay all traversals from recorded predictions. It separately checks the original zero contribution and both updates to the adapter weights.

The earlier training protocol starts with post-trained Qwen3.5-0.8B on 9×9 with {data['simulations']}-simulation Monte Carlo tree search for both sides. A timing-only rule can select 7×7. Reinforcement learning uses the search visits as policy targets and the completed game as the reward, +1 for a win, 0 for a draw and -1 for a loss. The updated player generates the next block. We evaluate first with search, then without it. Base starts independently. Expert assistance is a separate later intervention.

## Files and interpretation

{analysis}

The [project mirror](tree/main/project) includes source, tests, environments, protocol, review reports, public site, paper and compact evidence. Each released run adds complete zstd-compressed trajectories under `runs/RUN_ID/blocks`. Every line represents one game with move IDs, legal actions, root visits, targets, final margin and outcome. Selection files fix optimizer order. Each `updates.jsonl.zst` contains the actual inputs, logits and value predictions used for each optimizer step. [Verify the training losses]({GIT}/blob/{revision}/docs/audit.md) without a GPU. Post-trained A development releases with an opening diagnostic include `opening-search.jsonl.zst`. These are the saved network responses needed to [replay search and isolate the second choice]({GIT}/blob/{revision}/docs/audit.md#replay-a-search-without-loading-qwen) without rerunning Qwen. Separate match files follow evaluation. See [the record format and replay instructions]({GIT}/blob/{revision}/docs/reproduce.md).

The [development restart]({GIT}/blob/{revision}/reports/reviews/08-recovery.md) compares a failed checkpoint attempt to the retained replay. Its separate `discarded-updates.jsonl.zst` accompanies the pilot release. Exclude these discarded predictions from the training budget and scores.

Study claims concern the fixed opponent panel. They do not measure human rank or unaided knowledge of Go rules. Never mix the development or scripted records into the registered test. Earlier exposure to Go is unknown. Original weights and third-party engines are retrieved separately, subject to their own terms.

[GitHub source]({GIT}/tree/{revision}) · [Paper]({GIT}/blob/{revision}/reports/paper.pdf) · [Preregistration]({GIT}/tree/preregistration-v1) · [Model collection]({COLLECTION})
""".encode()


def published_record(data,run):
    """A language experiment has its own file and stays outside the registered matrix."""
    if run in az_report.PLAYERS:
        return data[az_report.PLAYERS[run]]
    return next(x for x in data["runs"] if x["id"]==run)


def model_files(run,data,revision):
    """Group seeds under the same starting checkpoint and arm, retaining all original exports."""
    from .public_player import repository
    from .training import Workspace

    language = run in az_report.PLAYERS
    record = read_json(az_report.result_path(run) if language else RESULTS/"runs"/f"{run}.json")
    job = record["config"]["job"]
    item = published_record(data,run)
    start,arm = job["start"],job["arm"]
    kind = "dev" if not job["band"] else "study"
    repo = repository(job)
    source = snapshot(start)
    space = Workspace(LOCAL/run,DATA/"runs"/run)
    files = {f"{run}/"+k:space.raw/k for k in ("model.json","config.json","reload.json","training.json")}
    if "evaluation" in record:
        files[f"{run}/evaluation.json"] = space.raw/"evaluation.json"
    files["LICENSE"] = source/"LICENSE"
    for name in ("tokenizer.json","tokenizer_config.json","config.json"):
        files["original/"+name] = source/name
    for name,sha in record["reload"]["exports"].items():
        file = space.weights(name)
        if digest(file)!=sha:
            raise ValueError(f"Unverified export {name}")
        files[f"{run}/{name}.safetensors"] = file
    if language:
        if item!=record:
            raise ValueError("Rebuild the public language summary")
        files["README.md"] = az_report.card(record,revision).encode()
        return repo,files
    additional = ""
    if data.get("fit") and (kind,start,arm)==("dev","post","A"):
        from .fit_check import RESULT, verify
        from .fit_report import note

        source_id = data["fit"]["source_run"]
        if source_id==run:
            verify(space.raw)
            if digest(space.weights("fixed"))!=read_json(RESULT)["fixed_sha256"]:
                raise ValueError("Fixed-batch export differs from the verified artifact")
            files[f"{run}/fixed.safetensors"] = space.weights("fixed")
            files[f"{run}/fixed-batch.json"] = RESULT
        additional = (note(data["fit"])+f" [Procedure and examples]({GIT}/blob/{revision}/reports/"
                      f"experiments/fixed-batch/experiment.md). Use `go-study play {source_id} --checkpoint fixed` "
                      "only to inspect this diagnostic. It has no match scores.\n\n")
    checkpoint = DESIGN["base" if start=="random" else start]
    base = f"base_model: {checkpoint['id']}\n" if start!="random" else ""
    manifest = [r for r in data["runs"] if (r["kind"]=="study")==bool(job["band"])
                and r["start"]==start and r["arm"]==arm]
    entries = "\n".join(f"| [{r['id']}](tree/main/{r['id']}) | {r['kind']} | {r['updates']} | "
                        f"{scores(r,'puct')} | {scores(r,'direct')} |" for r in manifest)
    example = record["reload"]["example"]
    action = record["model"]["tokens"][example["search_moves"][0]]["point"]
    origin = (f"Random initialization of the text architecture from {checkpoint['id']}." if start=="random"
              else f"Loaded [{checkpoint['id']}](https://huggingface.co/{checkpoint['id']}/tree/{checkpoint['revision']}).")
    files["README.md"] = f"""---
license: apache-2.0
{base}tags:
- reinforcement-learning
- go
- mcts
datasets:
- {DESIGN['hub']}
---
# Qwen Go · {kind} · {start} {arm}

[Study progress at this release]({GIT}/blob/{revision}/reports/progress.md) · [Latest study results]({HUB})

{study_text(data)}

{decision_link(data,revision)}

{origin} The numerical pilots started independently from the post-trained and Base releases. Each self-play game uses tree search for both colors. The policy fits the search targets and the value fits signed terminal rewards. The fixed opponent evaluation starts with search enabled before direct play on identical pairings. The columns below refer to that panel. The separate [head-to-head matches]({GIT}/blob/{revision}/reports/runs.md#head-to-head-priority) compare each player with its own start. [Design and interventions]({GIT}/blob/{revision}/reports/preregistration.md).

| Run | Role | Updates | Searched score | Direct score |
|---|---|---:|---|---|
{entries}

{additional}## Export format and limitations

Run folders hold custom text-player tensors. Released LoRA and heads-only variants require the indicated frozen original. Full updates and random starts include all text parameters. The original vision model is not used. Restore with [the pinned player]({GIT}/blob/{revision}/src/go_study/model.py) and the [setup guide]({GIT}/blob/{revision}/docs/reproduce.md). See the included Apache license. Game rewards or a successful reload do not establish strength.

## Try the released player

With the [checkout and CUDA environment]({GIT}/blob/{revision}/docs/reproduce.md#restore-a-published-player), run the following to verify the final checkpoint and reproduce the empty-board search. No maintainer credentials or optimizer files are required.

```powershell
uv run --no-sync go-study play {run}
uv run --no-sync go-study play {run} --moves D4 E4
```

## Example from {item['id']}

```text
{example['prompts'][0]}```

The exported model with standard MCTS chose **{action}**. The [exact logits, values and visits](resolve/main/{run}/reload.json) are a reload check, not an optimality label. [Game histories]({HUB}/tree/main/runs/{run}) · [Interactive results]({SITE})
""".encode()
    return repo,files


def publish(stage,run=None):
    """Verify the public code, all mirrored objects and collection membership before writing receipts."""
    from .phases import RECEIPT, git_revision

    revision = git_revision()
    if git("branch","--show-current")!="main" or (stage=="preflight")!= (run is None):
        raise ValueError("Publish main with a run ID only for trained or evaluated stages")
    label = stage+("-"+run if run else "")
    data = read_json(RESULTS/"study.json")
    files = project_files()
    files["README.md"] = dataset_card(data,revision)
    if (d:=data.get("values")) and not any(r["id"]==d["run_id"] for r in data["runs"]):
        files.update(pilot_files(d))
    if (b:=data.get("batches")) and (run is None or run==b["run_id"]):
        files.update(batch_files(data))
    if run:
        info = published_record(data,run)
        if (stage=="evaluated") != bool(info.get("evaluation")):
            raise ValueError("Run status differs")
        files.update(raw_files(run))
        files.update(challenge_files(data.get("challenges",[]),run))
    api,public = HfApi(),HfApi(token=False)
    if api.whoami()["name"] != DESIGN["hub"].split("/")[0]:
        raise RuntimeError("Wrong upload identity")
    repos = [("dataset",DESIGN["hub"],files,"Research code, paper, design and verified trajectories.")]
    if run:
        repo,models = model_files(run,data,revision)
        repos.append(("model",repo,models,"Qwen Go player with per-run examples and verified model exports."))
    receipt = {"stage":label,"github":revision,"artifacts":{},"source_pr":gh("/commits/"+revision+"/pulls")[0]["html_url"]}
    for kind,repo,objects,note in repos:
        api.create_repo(repo,repo_type=kind,private=False,exist_ok=True)
        sha = transfer(api,public,repo,kind,objects,"Release "+label+" from "+revision[:10])
        api.add_collection_item(DESIGN["collection"],repo,kind,note=note,exists_ok=True)
        receipt["artifacts"][repo] = {"revision":sha,"files":len(objects)}
        print(now(),"Verified",kind,repo,sha,flush=True)
    collection = public.get_collection(DESIGN["collection"])
    if collection.private or not all(any(item.item_id==repo and item.item_type==kind
                                        for item in collection.items) for kind,repo,_,_ in repos):
        raise RuntimeError("Missing or private collection entry")
    receipt.update(verified=True,pages=check_web(revision),at=now(),
                   hub=receipt["artifacts"][DESIGN["hub"]]["revision"])
    write_json(RECEIPT.parent/f"{label}.json",receipt)
    write_json(RECEIPT.parent/f"{label}-{revision}.json",receipt)
    write_json(RECEIPT,receipt)
    print(json.dumps(receipt,indent=2))
