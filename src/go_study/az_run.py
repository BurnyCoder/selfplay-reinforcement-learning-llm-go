"""Train, freeze and evaluate the primary AlphaZero language player in separate release stages."""
from collections import Counter
from dataclasses import asdict
from statistics import mean

import numpy as np
import torch

from . import audit
from .az_diagnostics import ROOT_MEANS, root_stats, terminal_edge
from .az_match import ORDER, difference, matches, played, qualify
from .az_model import LanguagePlayer, codec_for, request, specification, verify_decision
from .az_numbers import DigitCodec, digit_summary, ratings
from .az_report import match_start, names, result_path
from .go import State, coordinate, verify_replay
from .phases import require_release, train
from .records import Journal, now, read_json, read_lines, write_json
from .registry import digest, stable_seed
from .rollout import game_id, record
from .search import choose, softmax
from .training import BATCH, Workspace
from .verbal import CFG, DIGIT_RUN, NAME, TERMINAL_RUN, settings


def example(state,d,move,winner):
    """Report the pre-search preference and the single actual move separately."""
    text = d["text"]
    return {"board":list(state.rows),"turn":state.turn,"prompt":text.get("prompt"),"reason":text["reason"],
            "tokens":text.get("tokens"),"stop":text["stop"],"token":text["move"],"action":coordinate(9,move),
            "move":move,"favorite":coordinate(9,int(np.argmax(d["policy"]))),"reward":state.turn*winner,
            **{k:d[k] for k in ("visits","policy","value")},
            **{k:text[k] for k in ("wdl","digits","digit_tokens") if k in text}}


def language_probe(player,spec,states):
    """A fresh batch in both processes checks text, numeric outputs and complete visit counts."""
    player.answers = None
    player.memo.clear()
    seeds = [stable_seed(spec.job.seed,"reload",i) for i in range(len(states))]
    choices = choose(states,player.predict,seeds,"alphazero",train=False,trials=spec.trials)
    for s,c in zip(states,choices,strict=True):
        verify_decision(player.codec,s,record(c,s),c.move,spec.trials,evaluation=True)
    return {"prompts":[c.text["prompt"] for c in choices],"reasons":[c.text["reason"] for c in choices],
            "tokens":[c.text["tokens"] for c in choices],"logits":[c.text["logits"] for c in choices],
            **{k:[c.text[k] for c in choices] for k in ("wdl","digits","digit_tokens") if k in choices[0].text},
            "values":[c.value for c in choices],
            "policy":[c.probabilities.tolist() for c in choices],
            "search_moves":[c.move for c in choices],"visits":[c.visits.tolist() for c in choices]}


def inspect_training(spec, raw, codec, stats):
    """Independently verify all training decisions, including positions never sampled for learning."""
    rows,examples = [],{}
    for block,info in zip(range(1,spec.blocks+1),stats["blocks"],strict=True):
        counts,phrases = Counter(),Counter()
        games = list(read_lines(raw/"blocks"/f"{block:02d}.jsonl.zst"))
        original = specification().job if spec.job.run_id==TERMINAL_RUN and block==1 else spec.job
        for index,g in enumerate(games):
            if (g["id"]!=game_id(original,block,index) or g["actor_block"]!=block-1 or
                    g["margin"]!=verify_replay(spec.size,g["moves"]) or g["source"]!="pure"
                    or g["size"]!=spec.size or g["search"]!="alphazero"):
                raise ValueError("Invalid training origin or score")
            s = State(spec.size)
            for ply,(m,d) in enumerate(zip(g["moves"],g["decisions"],strict=True)):
                verify_decision(codec,s,d,m,spec.trials,evaluation=ply>=CFG["sampling_moves"])
                terminal_edge(s,d)
                counts.update(root_stats(d,s.turn*g["winner"]))
                if isinstance(codec,DigitCodec):
                    counts.update(ratings(d))
                p = np.asarray(d["policy"])
                length = len(d["text"]["tokens"])-1
                counts["longest"] = max(length,counts["longest"])
                counts.update(positions=1,reason_tokens=length,empty=int(not d["text"]["reason"].strip()),
                              visits=sum(d["visits"]),
                              passes=int(m==s.pass_move),pass_probability=p[-1],evaluations=d["evaluations"],
                              distinct=int(np.count_nonzero(d["visits"])),entropy=-float((p[p>0]*np.log(p[p>0])).sum()))
                phrases[d["text"]["reason"]] += 1
                # First occupied-board example per outcome in the final block. No quality filter.
                label = str(s.turn*g["winner"])
                if block==spec.blocks and any(s.stones) and label not in examples:
                    examples[label] = dict(example(s,d,m,g["winner"]),game=g["id"],ply=ply+1)
                s = s.play(m)
            if s.winner!=g["winner"]:
                raise ValueError("Wrong result")
            counts[("black" if s.winner>0 else "white" if s.winner<0 else "draw")] += 1
        n = counts["positions"]
        if (len(games)!=info["games"] or n!=info["positions"] or n<spec.volume or
                counts["evaluations"]!=info["evaluations"] or info["examples"]!=n//BATCH*BATCH
                or len(games)%spec.parallel or sum(len(g["moves"]) for g in games[:-spec.parallel])>=spec.volume):
            raise ValueError("Wrong block size or training exposure")
        # Count a repeated position every time it influenced training, exactly as in the loss audit.
        sample = audit.examples(raw,block,info)
        rows.append({"block":block,"games":len(games),"positions":n,"examples":info["examples"],
                     "distinct_examples":len({x["id"] for x in sample}),
                     "mean_reward":mean(x["outcome"] for x in sample),
                     "distinct_reasons":len(phrases),"most_common":phrases.most_common(1)[0][0],
                     "most_common_count":max(phrases.values()),"mean_length":counts["reason_tokens"]/n,
                     "longest":counts["longest"],"empty":counts["empty"],
                     **({"ratings":digit_summary(counts,n)} if isinstance(codec,DigitCodec) else {}),
                     **{k:counts[k] for k in ("black","white","draw","passes","visits","evaluations")},
                     **{k:float(counts[k]/n) for k in ("distinct","pass_probability","entropy",*ROOT_MEANS)}})
    return {"blocks":rows,"examples":examples}


def reason_effect(rows):
    """Descriptive output sensitivity, never a reward or a match result."""
    if not rows or any(not 0<=r["tv"]<=1+1e-8 or not 0<=r["dv"]<=2 for r in rows):
        raise ValueError("Invalid reason comparison")
    return {"positions":len(rows),"changed_text":sum(r["original"]!=r["donor"] for r in rows),
            "mean_tv":mean(r["tv"] for r in rows),"mean_absolute_value_change":mean(r["dv"] for r in rows),
            "changed_top":sum(r["different_move"] for r in rows)}


def contrast(pairs,codec):
    """Hold board, side and legality fixed. TV is half the L1 distance between the legal policies."""
    effects = []
    changed = 0
    for r in pairs:
        # The two natural end markers are not part of the readout. A visible string can
        # also have more than one encoding. Retain the original tokenization for inference.
        original,donor = (ids[:-1] for ids in r["tokens"])
        changed += int(original!=donor)
        mask = np.array(r["legal"])
        a,b = (softmax(np.asarray(x)[mask]) for x in r["logits"])
        effects.append({"original":codec.decode(original),"donor":codec.decode(donor),
                        "tv":float(np.abs(a-b).sum()/2),"dv":abs(r["values"][0]-r["values"][1]),
                        "different_move":bool(a.argmax()!=b.argmax())})
    return dict(reason_effect(effects),changed_tokens=changed)


def interventions(raw,checkpoint):
    """Take each opening's Black root for this export and cycle reasons within the same depth."""
    color = 1 if checkpoint=="final" else -1
    games = [g for g in read_lines(raw/"primary.jsonl.zst") if g["color"]==color]
    width = CFG["pairs_per_length"]
    for i,g in enumerate(games):
        source = games[i-i%width+(i+1)%width]
        a,b = (request(game["decisions"][0]) for game in (g,source))
        yield {"opening":i,"prompt":a["prompt"],"tokens":[a["tokens"],b["tokens"]],
               "legal":g["decisions"][0]["legal"]}


def check_readout(codec,r):
    """Check that the parsed output used for a swap is also its recorded forward prediction."""
    if isinstance(codec,DigitCodec):
        if "wdl" in r:
            raise ValueError("A digit response cannot include an outcome distribution")
        keys = ("digits","digit_tokens","digit_logits")
        fields = zip(*(r[k] for k in keys),strict=True)
        for group,logits,v in zip(fields,r["logits"],r["values"],strict=True):
            scores,value = codec.parse(dict(zip(keys,group,strict=True)))
            if scores!=logits or value!=v:
                raise ValueError("Wrong scores in digit comparison")
    else:
        for wdl,v in zip(r["wdl"],r["values"],strict=True):
            if (len(wdl)!=3 or min(wdl)<0 or not np.isclose(sum(wdl),1,atol=2e-6)
                    or not np.isclose(wdl[0]-wdl[2],v,atol=1e-7)):
                raise ValueError("Wrong value in outcome comparison")


@torch.inference_mode()
def replace_reasons(player,raw,checkpoint,log):
    """A matched width within each pair prevents padding changes from driving same-text controls."""
    rows = []
    for item in interventions(raw,checkpoint):
        prompts = [{"prompt":item["prompt"],"tokens":r} for r in item["tokens"]]
        logits,v = player(*player.inputs(prompts))
        row = dict(item,logits=logits.tolist(),values=v.tolist(),**player.output_fields())
        check_readout(player.codec,row)
        log.emit("intervention",checkpoint=checkpoint,**row)
        rows.append(row)
    write_json(raw/(checkpoint+"-reasons.json"),rows)
    return contrast(rows,player.codec)


def play_evaluation(spec,space):
    """Evaluation begins only with the verified training release of this same run."""
    from .az_storage import share_frozen

    run = spec.job.run_id
    revision = require_release("trained-"+run)["github"]
    saved = read_json(result_path(run))
    if saved.get("evaluation") or (space.raw/"evaluation.json").exists():
        raise ValueError("Evaluation already exists")
    weights = {k:saved["reload"]["exports"][k] for k in ("start","final")}
    with Journal(run+"-evaluation") as log:
        log.emit("starting",phase="evaluation",settings=asdict(spec),revision=revision,weights=weights)
        players = {}
        for checkpoint,sha in weights.items():
            if digest(space.weights(checkpoint))!=sha:
                raise ValueError("Unpublished export")
            player = LanguagePlayer(spec,log)
            player.reload(space.weights(checkpoint))
            player.enable_recovery(space.work/"evaluation-replies")
            players[checkpoint] = player.requires_grad_(False)
        shared = share_frozen(players["start"],players["final"])
        # Release only unused allocations before the first graph captures reference model storage.
        torch.cuda.empty_cache()
        log.emit("shared_storage",**shared)
        panels = matches(spec,space,log,players,weights)
        effects = {k:replace_reasons(p,space.raw,k,log) for k,p in players.items()}
        result = {"panels":panels,"weights":weights,"completed_at":now(),"revision":revision,"shared":shared,
                  "difference":difference(panels),"reason_effect":effects,"resources":log.meter.sample()}
        write_json(space.raw/"evaluation.json",result)
        log.emit("complete",scores={k:v["scores"] for k,v in panels.items()},reason_effect=effects)


def verify_evaluation(spec,raw,codec,evaluation,exports):
    """Rebuild the decision from raw moves and require the reserve exactly when eligible."""
    if evaluation["weights"]!={k:exports[k] for k in ("start","final")}:
        raise ValueError("Unmatched exports")
    panels = {}
    for key in ORDER:
        if key=="repeat" and not qualify(panels["primary"]["scores"]):
            if (raw/"repeat.jsonl.zst").exists():
                raise ValueError("Reserve used after a failed screen")
            continue
        panels[key] = played(spec,raw,key,codec)
    if evaluation["panels"]!=panels or evaluation["difference"]!=difference(panels):
        raise ValueError("Changed language match result")
    for checkpoint in ("start","final"):
        rows = read_json(raw/(checkpoint+"-reasons.json"))
        for item,expected in zip(rows,interventions(raw,checkpoint),strict=True):
            if any(item[k]!=v for k,v in expected.items()):
                raise ValueError("Wrong reason pair")
            check_readout(codec,item)
        if contrast(rows,codec)!=evaluation["reason_effect"][checkpoint]:
            raise ValueError("Changed reason intervention")


def freeze(spec,space,*,verify_only=False):
    """Build portable evidence from raw games. Public verification never reads private snapshots."""
    raw = space.raw
    data = {k:read_json(raw/(k+".json")) for k in ("config","model","training","reload")}
    run = spec.job.run_id
    path = result_path(run)
    codec = codec_for(run)
    model,stats,check = (data[k] for k in ("model","training","reload"))
    if (data["config"]!=asdict(spec) or model["language"]!=settings(run) or model["tokens"]!=codec.mapping()
            or model["outcome_ids"]!=codec.outcomes or not check["matched"] or stats["run_id"]!=run
            or len(set(check["exports"].values()))!=3 or not all(".lora_" in k for k in model["trainable"])):
        raise ValueError("Different player, tokenizer or weights")
    if run in (DIGIT_RUN,TERMINAL_RUN):
        match_start(check["exports"]["start"])
    from . import az_compare
    from .az_trace import audit_search

    data["observed"] = inspect_training(spec,raw,codec,stats)
    data["tree_replay"] = audit_search(raw,spec,codec,rebuild=not verify_only)
    if run in (NAME,TERMINAL_RUN):
        from . import az_shared
        from .az_trace import TRAIN

        data["shared_prefix_sha256"] = az_shared.search_digest(raw/TRAIN)
        if run==TERMINAL_RUN:
            data["terminal_replay"] = az_shared.verify_replay(raw,data["tree_replay"],data["shared_prefix_sha256"])
    data["selfplay_comparison"] = az_compare.training(raw)
    if verify_only:
        reference = read_json(path)
        data["audit"] = {**reference["audit"],"replay":audit.verify_updates(raw,stats)}
    else:
        if any(digest(space.weights(k))!=v for k,v in check["exports"].items()):
            raise ValueError("Export changed after reload")
        data["audit"] = audit.audit(space,data)
    from .az_first import reconcile

    reconcile(data,raw,spec,codec)
    if run==NAME:
        from . import az_late, az_restart

        second = list(read_lines(raw/"blocks"/"02.jsonl.zst"))
        for archive in (az_restart.FILE,az_restart.FOLLOWUP):
            if archive.is_file():
                az_restart.verify_prefix(read_json(archive),second)
        az_late.reconcile(read_json(az_late.PATH),second)
    if (raw/"evaluation.json").exists():
        data["evaluation"] = read_json(raw/"evaluation.json")
        verify_evaluation(spec,raw,codec,data["evaluation"],check["exports"])
        data["evaluation_trees"] = audit_search(raw,spec,codec,panels=data["evaluation"]["panels"],
                                                rebuild=not verify_only)
        data["opening_comparison"] = {name:az_compare.openings(raw/(name+".jsonl.zst"))
                                      for name in ("primary","repeat") if name in data["evaluation"]["panels"]}
    data["files"] = {name:digest(raw/name) for name in names(data)}
    if verify_only:
        if data!=reference:
            raise ValueError("Public evidence mismatch")
    else:
        if path.exists() and any(data.get(k)!=v for k,v in read_json(path).items() if k!="files"):
            raise ValueError("Cannot change an earlier release")
        write_json(path,data)
    return {"run":run,"updates":stats["updates"],"blocks":data["observed"]["blocks"],
            "losses":data["audit"]["replay"],"evaluated":"evaluation" in data}


def dispatch(stage, folder=None, *, digits=False, terminal=False, public=False):
    """Keep evaluation and publishing opt-in separate from fitting the first actor."""
    if digits and terminal:
        raise ValueError("Choose exactly one language experiment")
    if stage=="preview":
        from . import az_shared
        from .registry import LOCAL

        if not terminal or public:
            raise ValueError("Use az preview --terminal with the local or downloaded first block")
        data = az_shared.preview(folder or LOCAL/NAME)
        if az_shared.PROJECTED.exists():
            if data!=read_json(az_shared.PROJECTED):
                raise ValueError("Different draws than the pre-match preview")
        elif folder is None:
            write_json(az_shared.PROJECTED,data)
        return {k:v for k,v in data.items() if k!="examples"}
    spec = specification(TERMINAL_RUN if terminal else DIGIT_RUN if digits else NAME)
    if public:
        if stage!="verify" or folder is not None:
            raise ValueError("Use --public with verify and without --folder")
        from .az_public import verify

        return verify(spec)
    space = Workspace.for_job(spec.job)
    if folder is not None:
        if stage!="verify":
            raise ValueError("An external raw data folder is only for verification")
        space = Workspace(folder,None)
    if stage=="verify" or stage=="freeze":
        return freeze(spec,space,verify_only=stage=="verify")
    if stage=="evaluate":
        return play_evaluation(spec,space)
    if stage not in ("train","resume"):
        raise ValueError("Unknown language phase")
    return train(spec,resume=stage=="resume")
