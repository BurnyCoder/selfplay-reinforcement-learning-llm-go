"""Single entry point. Expensive inference dependencies are local to the commands that need them."""
import argparse
import json
import os
import re
import time
from pathlib import Path

from .registry import LOCAL, ROOT, overview


def run_id(text):
    """Allow only simple experiment IDs, never paths, in file-based commands."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,90}",text):
        raise argparse.ArgumentTypeError("Invalid run ID")
    return text


def main(argv=None):
    """Dispatch a complete phase from the pinned working tree."""
    parser = argparse.ArgumentParser(prog="go-study", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Verify preregistered assignments without model calls")
    download = sub.add_parser("fetch",help="Fetch the two Qwen releases and pinned KataGo assets without inference")
    download.add_argument("--tokenizers-only", action="store_true",
                          help="Download only the pinned Qwen tokenizer files for CPU reporting")
    check = sub.add_parser("check",help="Run scripted games, mock updates, replay and match verification")
    check.add_argument("--folder",type=Path,default=ROOT/".runtime"/f"scripted-{time.time_ns()}")
    pilot = sub.add_parser("pilot",help="Run post-trained A calibration, the pilot or a later control")
    pilot.add_argument("stage",help="time, main, a control such as base-A or a conditional search-post or search-base trial")
    speed = sub.add_parser("throughput",help="Verify CUDA graph replay on the selected released timing model")
    speed.add_argument("run",type=run_id)
    lock = sub.add_parser("lock",help="Freeze the measured study conditions once, before the first study job")
    lock.add_argument("--check",action="store_true",help="List outstanding development steps without writing")
    sub.add_parser("train",help="Train the next registered job after the protocol lock")
    duel = sub.add_parser("head-to-head",help="Compare the post-trained pilot's initial and final weights")
    match = duel.add_mutually_exclusive_group()
    match.add_argument("--play",action="store_true",help="Run or resume the development matches on CUDA")
    match.add_argument("--folder",type=Path,help="Verify against a downloaded pilot archive on CPU")
    challenge = sub.add_parser("challenge",help="Compare a trained Qwen checkpoint to its own start")
    challenge.add_argument("key",type=run_id,help="base, post-first, post-final, post-g, base-g, or the qualifying repeat")
    operation = challenge.add_mutually_exclusive_group()
    operation.add_argument("--play",action="store_true",help="Play or resume the next verified pair on CUDA")
    operation.add_argument("--folder",type=Path,help="Verify using a public source run folder on CPU")
    first = sub.add_parser("first-moves",help="Compare both Black players on every matched opening")
    first.add_argument("run",type=run_id)
    first.add_argument("--folder",type=Path,help="Verify against the signed-out match archive folder")
    fit = sub.add_parser("fit-check",help="Check whether the pilot can memorize four fixed examples")
    action = fit.add_mutually_exclusive_group()
    action.add_argument("--train",action="store_true",help="Run or resume the development diagnostic on CUDA")
    action.add_argument("--folder",type=Path,help="Verify against the released pilot game folder on CPU")
    pause = sub.add_parser("pause",help="Save and exit the named active training or evaluation worker")
    pause.add_argument("run",type=run_id)
    restart = sub.add_parser("resume",help="Resume interrupted training with the same configuration")
    restart.add_argument("run",type=run_id)
    evaluate = sub.add_parser("evaluate",help="Run or resume a published model's paired games")
    evaluate.add_argument("run",type=run_id)
    evaluate.add_argument("--backend",choices=["cuda","eigen"],default="cuda")
    play = sub.add_parser("play",help="Restore a public player and search a legal move history")
    play.add_argument("run",type=run_id)
    play.add_argument("--checkpoint",choices=("start","first","final","fixed"),default="final")
    play.add_argument("--moves",nargs="*",default=[],metavar="POINT")
    replay = sub.add_parser("replay",help="Independently replay one saved game")
    replay.add_argument("file",type=Path)
    replay.add_argument("--index",type=int,default=0)
    freeze = sub.add_parser("freeze",help="Verify all raw records for one run and freeze a public summary")
    freeze.add_argument("run",type=run_id)
    verify = sub.add_parser("verify-updates",help="Recompute all policy and outcome losses without a model")
    verify.add_argument("run",type=run_id)
    verify.add_argument("--folder",type=Path,help="Local directory containing the public run files")
    matches = sub.add_parser("verify-matches",help="Recount released panels and paired decisions on CPU")
    matches.add_argument("run",type=run_id)
    matches.add_argument("--folder",type=Path,help="Local directory containing the public run files")
    recovery = sub.add_parser("verify-recovery",help="Reconstruct both attempts at the interrupted pilot block")
    recovery.add_argument("--folder",type=Path,help="Directory containing the public pilot files")
    az = sub.add_parser("az",help="Primary reasoning-first AlphaZero experiment")
    az.add_argument("stage",choices=["train","resume","freeze","evaluate","verify","preview"])
    az.add_argument("--folder",type=Path,help="Verify games in a downloaded run folder")
    az.add_argument("--public",action="store_true",help="Fetch and verify public games and adapters on CPU")
    variants = az.add_mutually_exclusive_group()
    variants.add_argument("--digits",action="store_true",help="Use the separate written score and value player")
    variants.add_argument("--terminal",action="store_true",help="Use the conditional verified-pass replay player")
    verbal = sub.add_parser("language",help="Check real public move recommendations against saved Go boards")
    verbal.add_argument("--generate",action="store_true",help="Generate the initial archive once on the verified GPU")
    examples = sub.add_parser("decisions",help="Verify two training-time move choices and their alternatives")
    examples.add_argument("--folder",type=Path,help="Verify from the public pilot files without writing")
    uniform = sub.add_parser("uniform-audit",help="Recount actual random games and explain a terminal pass")
    uniform.add_argument("--folder",type=Path,help="Verify using the public pilot match archive")
    passes = sub.add_parser("training-passes",help="Reconstruct pass targets in the selected pilot sample")
    passes.add_argument("--folder",type=Path,help="Verify against a public pilot directory without writing")
    draws = sub.add_parser("pilot-draws",help="Decompose scores in the published pilot sample")
    draws.add_argument("--folder",type=Path,help="Verify against a public pilot directory without writing")
    batches = sub.add_parser("pilot-batches",help="Replay every actor call in the first public pilot prefix")
    batches.add_argument("--folder",type=Path,help="Verify against a public pilot directory without writing")
    values = sub.add_parser("pilot-values",help="Compare the pilot's root predictions to its own game results")
    values.add_argument("--folder",type=Path,help="Verify against a public pilot directory without writing")
    contrast = sub.add_parser("compare-search",help="Verify the matched Gumbel and PUCT opening counts")
    contrast.add_argument("run",type=run_id)
    contrast.add_argument("--folder",type=Path,help="Directory containing both public run folders")
    history = sub.add_parser("history-masks",help="Measure the effect of earlier boards on legal self-play moves")
    history.add_argument("run",type=run_id)
    history.add_argument("--folder",type=Path,help="Verify against a public run folder without writing")
    visits = sub.add_parser("root-visits",help="Reconstruct the first PUCT traversal on frozen games")
    visits.add_argument("run",type=run_id)
    visits.add_argument("--folder",type=Path,help="Verify against an independent public data download")
    sub.add_parser("status",help="Save an outcome-free progress snapshot from the current journal")
    report = sub.add_parser("report",help="Rebuild the public manuscript, site evidence, figures and tables")
    report.add_argument("--screenshots",action="store_true",help="Also render desktop and phone figures in Chromium")
    sub.add_parser("serve",help="Serve the live dashboard on the local loopback port")
    release = sub.add_parser("publish",help="Upload and verify public records from the merged commit")
    release.add_argument("stage",choices=("preflight","trained","evaluated"))
    release.add_argument("run",type=run_id,nargs="?")
    args = parser.parse_args(argv)
    if args.command=="head-to-head" and not args.play:
        from .head_to_head import verify

        print(json.dumps(verify(args.folder),indent=2))
        return
    if args.command=="challenge" and not args.play:
        from .challenges import verify

        print(json.dumps(verify(args.key,args.folder),indent=2))
        return
    if args.command=="first-moves":
        from .first_moves import run

        print(json.dumps(run(args.run,args.folder),indent=2))
        return
    if args.command=="fit-check" and not args.train:
        from .fit_check import verify

        print(json.dumps(verify(args.folder),indent=2))
        return
    if args.command=="pause":
        from .records import request_pause

        print(request_pause(args.run))
        return
    if args.command=="publish":
        from .publication import publish

        publish(args.stage,args.run)
        return
    if args.command=="serve":
        from .monitor import serve

        serve()
        return
    if args.command=="verify-recovery":
        from .records import read_json
        from .recovery import SUMMARY, verify

        paired = verify(args.folder or LOCAL/read_json(SUMMARY)["run_id"])
        print(json.dumps({k:v for k,v in paired.items() if k!="steps"},indent=2))
        return
    if args.command=="verify-matches":
        from .paired_play import verify
        from .records import read_json
        from .registry import RESULTS

        saved = read_json(RESULTS/"runs"/f"{args.run}.json")
        if saved["config"]["job"]["run_id"]!=args.run or "evaluation" not in saved:
            raise ValueError("Expected an evaluated run")
        print(json.dumps(verify(args.folder or LOCAL/args.run,saved),indent=2))
        return
    if args.command=="verify-updates":
        from .audit import verify_updates
        from .records import read_json
        from .registry import RESULTS

        saved = read_json(RESULTS/"runs"/f"{args.run}.json")
        result = verify_updates(args.folder or LOCAL/args.run,saved["training"])
        if any(result[k]!=saved["audit"]["replay"][k] for k in ("steps","examples","sha256")):
            raise ValueError("Replayed outputs differ from the frozen result")
        print(json.dumps(result,indent=2))
        return
    if args.command=="az":
        from .az_run import dispatch

        result = dispatch(args.stage,args.folder,digits=args.digits,terminal=args.terminal,public=args.public)
        if result is not None:
            print(json.dumps(result,indent=2))
        return
    if args.command=="language":
        from .language_probe import check_tokens, generate

        print(json.dumps({"answers":generate() if args.generate else check_tokens()}))
        return
    if args.command=="decisions":
        from .decision_examples import run

        print(json.dumps(run(args.folder),indent=2))
        return
    if args.command=="uniform-audit":
        from .uniform_audit import run

        print(json.dumps(run(args.folder),indent=2))
        return
    if args.command=="training-passes":
        from .training_passes import note, run

        print(note(run(args.folder)))
        return
    if args.command=="pilot-draws":
        from .draw_scores import run

        print(json.dumps(run(args.folder),indent=2))
        return
    if args.command=="pilot-batches":
        from .actor_batches import run

        print(json.dumps(run(args.folder),indent=2))
        return
    if args.command=="pilot-values":
        from .value_check import run

        print(json.dumps(run(args.folder),indent=2))
        return
    if args.command=="compare-search":
        from .gumbel_audit import comparison
        from .phases import load_spec
        from .records import read_json
        from .registry import RESULTS

        saved = read_json(RESULTS/"runs"/f"{args.run}.json")
        base = args.folder or LOCAL
        result = comparison(load_spec(base/args.run),saved,base)
        if result!=saved["matched_search"]:
            raise ValueError("Mismatched first searches")
        print(json.dumps(result,indent=2))
        return
    if args.command=="history-masks":
        from .history_audit import run

        print(json.dumps(run(args.run,args.folder),indent=2))
        return
    if args.command=="root-visits":
        from .root_visits import run

        print(json.dumps(run(args.run,args.folder),indent=2))
        return
    if args.command=="status":
        from .progress import capture, status_text

        print(status_text(capture()))
        return
    if args.command=="report":
        from .reports import build

        data = build()
        if args.screenshots:
            from .screenshots import figures

            figures(data["example"])
        print(json.dumps(data["counts"],indent=2))
        return
    if args.command=="freeze":
        from .evidence import freeze

        freeze(args.run)
        return
    if args.command == "plan":
        print(json.dumps(overview(), indent=2))
        return
    if args.command == "fetch":
        from .encoding import fetch
        fetch(tokenizers_only=args.tokenizers_only)
        if args.tokenizers_only:
            return
        from .katago import ASSETS, asset
        for name in ASSETS:
            print(asset(name,download=True).name)
        return
    if args.command == "replay":
        from .go import replay, verify_replay
        from .records import read_lines

        game = next(g for i,g in enumerate(read_lines(args.file)) if i==args.index)
        state = replay(game["size"],game["moves"])
        margin = verify_replay(state.size,state.moves)
        if margin != game["margin"] or state.margin!=margin or state.winner!=game["winner"]:
            raise ValueError("Independent replay differs")
        print(json.dumps({"board":state.rows,"plies":len(state.moves),"margin":margin,"winner":state.winner}))
        return
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    from . import phases

    if args.command=="lock" and args.check:
        from .study_lock import LOCK, lock_status, verify

        if LOCK.exists():
            verify()
        print(json.dumps(lock_status(),indent=2))
        return
    if args.command == "check":
        phases.rehearsal(args.folder)
        return
    from filelock import FileLock

    guard = ROOT/".runtime"/"gpu.lock"
    guard.parent.mkdir(exist_ok=True)
    with FileLock(guard,timeout=0):
        if args.command=="lock":
            from .study_lock import create

            print(json.dumps(create(),indent=2))
        elif args.command=="head-to-head":
            from .head_to_head import run as compare_checkpoints

            compare_checkpoints()
        elif args.command=="challenge":
            from .challenges import play as challenge_player

            challenge_player(args.key)
        elif args.command=="fit-check":
            from .fit_run import train

            train()
        elif args.command=="play":
            from .public_player import play as decide

            decide(args.run,args.checkpoint,args.moves)
        elif args.command=="throughput":
            from .throughput import benchmark

            benchmark(args.run)
        elif args.command=="pilot":
            phases.train(phases.pilot_spec(args.stage))
        elif args.command=="train":
            phases.train(phases.study_spec())
        else:
            spec = phases.load_spec(LOCAL/args.run)
            if args.run != spec.job.run_id:
                raise ValueError("Wrong result folder")
            if args.command=="resume":
                phases.train(spec,resume=True)
            elif args.command=="evaluate":
                phases.evaluate(spec,args.backend)


if __name__ == "__main__":
    main()
