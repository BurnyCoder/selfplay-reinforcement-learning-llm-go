"""Restore a public player without maintainer credentials, logs, receipts or optimizer state.

Pinned originals are fetched by revision. Verify the per-run safetensors export
against the digest in this checkout, even when the Hub returns a cached file.
https://huggingface.co/docs/huggingface_hub/en/guides/download
"""
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

from .go import action, coordinate, replay
from .records import Journal, read_json
from .registry import CACHE, DESIGN, RESULTS, Job, digest, jobs, stable_seed
from .rollout import record
from .search import choose


def repository(job):
    """Use a separate model repository for development and each registered arm."""
    start,arm = job["start"],job["arm"]
    if arm in ("L","N","S"):
        from .verbal import DIGIT_RUN, NAME, TERMINAL_RUN, settings

        run = {"L":NAME,"N":DIGIT_RUN,"S":TERMINAL_RUN}[arm]
        if start!="post" or job.get("run_id")!=run or job.get("band")!=0:
            raise ValueError("Wrong language checkpoint")
        return settings(run)["model"]
    if not any(j.start==start and j.arm==arm for j in jobs()):
        raise ValueError("Unregistered checkpoint family")
    role = "study" if job["band"] else "dev"
    return f"{DESIGN['hub']}-{role}-{start}-{arm.lower()}"


def checkpoint(frozen,name,fetch=hf_hub_download):
    """The expected hash is from the project, independent of the file supplied by the Hub."""
    job = frozen["config"]["job"]
    exports = frozen["reload"]["exports"]
    if name=="fixed":
        from .fit_check import RESULT

        diagnostic = read_json(RESULT) if RESULT.is_file() else {}
        if (job["band"] or job["run_id"]!=diagnostic.get("source_run") or
                exports.get("start")!=diagnostic.get("start_sha256")):
            raise ValueError("No matching diagnostic weights for this player")
        exports = {"fixed":diagnostic["fixed_sha256"]}
    if name not in ("start","first","final","fixed") or name not in exports:
        raise ValueError("No matching checkpoint in the published evidence")
    path = Path(fetch(repo_id=repository(job),filename=f"{job['run_id']}/{name}.safetensors",
                      token=False,cache_dir=CACHE))
    if digest(path)!=exports[name]:
        raise ValueError("Public player differs from the frozen export")
    return path


def board(size,moves):
    """A full GTP coordinate prefix keeps passes and positional superko reproducible."""
    state = replay(size,[action(size,m) for m in moves])
    if state.done:
        raise ValueError("A game ended by two passes has no next decision")
    return state


def compare_probe(expected,observed):
    """Apply the same output tolerances and discrete agreement checks as the training release."""
    for k in ("prompts","search_moves","visits"):
        if expected[k]!=observed[k]:
            raise ValueError(f"Different {k} in the public checkpoint probe")
    for k in ("reasons","tokens","digits","digit_tokens"):
        if (k in expected)!=(k in observed) or expected.get(k)!=observed.get(k):
            raise ValueError("Different generated language or digit tokens")
    if ("wdl" in expected)!=("wdl" in observed):
        raise ValueError("Different outcome token format")
    for k in (("logits","values","wdl") if "wdl" in expected else ("logits","values")):
        a,b = np.asarray(expected[k]),np.asarray(observed[k])
        if a.shape!=b.shape or not np.allclose(a,b,atol=1e-5,rtol=1e-5):
            raise ValueError(f"Different {k} in the public checkpoint probe")


def fetch_originals(job,log):
    """Both tokenizers are required. Only the selected released decoder needs weight files."""
    for key in DESIGN["order"]:
        cfg = DESIGN[key]
        include = ["config.json","tokenizer.json"]
        if key==job.start:
            include.extend(["*.safetensors","model.safetensors.index.json"])
        log.emit("loading",stage="original inputs",checkpoint=cfg["id"],revision=cfg["revision"])
        snapshot_download(cfg["id"],revision=cfg["revision"],cache_dir=CACHE,
                          allow_patterns=include,token=False)


def play(run,name,moves):
    """Run a new decision with the public weights and leave the research data untouched."""
    from .model import Player
    from .phases import probe
    from .training import Spec
    from .verbal import DIGIT_RUN, NAME, TERMINAL_RUN

    language = run in (NAME,DIGIT_RUN,TERMINAL_RUN)
    frozen = read_json(RESULTS/("language" if language else "runs")/f"{run}.json")
    cfg = frozen["config"].copy()
    job = Job(**cfg.pop("job"))
    spec = Spec(job=job,**cfg)
    if run!=job.run_id or not frozen["reload"]["matched"]:
        raise ValueError("Unverified public player")
    state = board(spec.size,moves)
    with Journal("public-"+run) as log:
        log.emit("loading",stage="download and verify",run=run,checkpoint=name)
        export = checkpoint(frozen,name)
        fetch_originals(job,log)
        if language:
            from .az_model import LanguagePlayer
            from .encoding import snapshot

            if not (snapshot(job.start)/"tokenizer_config.json").exists():
                snapshot_download(DESIGN[job.start]["id"],revision=DESIGN[job.start]["revision"],cache_dir=CACHE,
                                  allow_patterns=["tokenizer_config.json","chat_template.jinja"],token=False)
            player = LanguagePlayer(spec,log)
        else:
            player = Player(job,spec.size,log)
        if player.codec.mapping()!=frozen["model"]["tokens"]:
            raise ValueError("Different token-to-move mapping")
        player.reload(export)
        if name=="final":
            actual = probe(player,spec)
            compare_probe(frozen["reload"]["example"],actual)
            log.emit("verified",stage="public reload",checkpoint=name,sha256=digest(export),
                     moves=actual["search_moves"],visits=actual["visits"])
            if not moves:
                # The exact batch and random tie stream of the published empty-board example.
                info = {}
                if language:
                    from .az_tokens import point as sgf_point

                    info = {"reason":actual["reasons"][0],"policy":actual["policy"][0],
                            **{k:actual[k][0] for k in ("wdl","digits","digit_tokens") if k in actual},
                            "token":" "+sgf_point(actual["search_moves"][0])}
                log.emit("complete",action=coordinate(spec.size,actual["search_moves"][0]),
                         prompt=actual["prompts"][0] if info else state.prompt,visits=actual["visits"][0],
                         value=actual["values"][0],**info)
                return
        seed = stable_seed(job.seed,"public",state.moves)
        mode = "alphazero" if language else "puct"
        decision = choose([state],player.predict,[seed],mode,train=False,trials=spec.trials)[0]
        point = coordinate(spec.size,decision.move)
        prompt = decision.text["prompt"] if decision.text else state.prompt
        log.emit("move",board=state.rows,prompt=prompt,turn=state.turn,action=point,
                 moves=list(state.moves)+[decision.move],last=decision.move,ply=len(state.moves)+1,
                 game=run,**record(decision,state))
        log.emit("complete",action=point,visits=decision.visits.tolist(),value=decision.value)
