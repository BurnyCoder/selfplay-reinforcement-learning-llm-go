"""Search-first evaluation with color swaps, reusable opponent streams and atomic match batches."""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import batched, groupby

import numpy as np

from .analysis import SETTINGS, aggregate, gains
from .bots import basic
from .go import State, coordinate, replay, verify_replay
from .openings import bank, family, history_key
from .records import (
    Paused,
    now,
    pause_requested,
    read_json,
    read_lines,
    sync_journal,
    write_json,
    write_lines,
)
from .registry import DESIGN, digest, stable_seed
from .rollout import finish, record
from .search import choose
from .uct import library, uct


def stages(job):
    """Both initial and final checkpoints with search precede all direct decisions."""
    pairs = [(m,c) for m in ("puct","direct") for c in ("start","final")]
    if job.interim_games:
        pairs.append(("direct","first"))
    return pairs


def openings(spec):
    """Four balanced development openings, one per depth. Never preview test matches."""
    test, dev = bank(spec.size)
    return dev[::DESIGN["evaluation"]["per_length"]] if spec.job.pilot else test


def matches(spec, checkpoint):
    """The pair identifier excludes run, mode and model. The same colors face the same RNG streams."""
    items = []
    for bot in SETTINGS[:2] if checkpoint == "first" else SETTINGS:
        for index, opening in enumerate(openings(spec)):
            for color in (1,-1):
                seed = stable_seed(DESIGN["evaluation"]["opponent_seed"],spec.size,opening,bot,color)
                items.append({"opponent":bot, "opening_id":index, "opening":list(opening),
                              "color":color, "size":spec.size, "match_seed":seed})
    return items


def overlap(games, histories):
    """Audit the training pool against the frozen opening families, including later transpositions."""
    size = None
    exact, ordered, positions = set(), set(), set()
    prefixes, prefix_counts = {}, {}
    longest = 0
    for g in games:
        if size is None:
            size = g["size"]
            targets = {family(replay(size,h)):i for i,h in enumerate(histories)}
            by_history = {history_key(size,h):i for i,h in enumerate(histories)}
            by_exact = {tuple(h):i for i,h in enumerate(histories)}
            for h in histories:
                for depth in range(1,len(h)+1):
                    prefixes.setdefault(depth,set()).add(history_key(size,h[:depth]))
        if size != g["size"]:
            raise ValueError("Mixed board sizes")
        s = State(size)
        for depth,move in enumerate(g["moves"],1):
            s = s.play(move)
            if depth in prefixes:
                key = history_key(size,s.moves)
                if key in prefixes[depth]:
                    prefix_counts[depth] = prefix_counts.get(depth,0)+1
                    longest = max(longest,depth)
                if key in by_history:
                    ordered.add(by_history[key])
                if s.moves in by_exact:
                    exact.add(by_exact[s.moves])
            # All openings are even-length. Discard impossible stone counts before symmetry transforms.
            if s.turn == 1 and (s.black|s.white).bit_count() <= max(map(len,histories)):
                index = targets.get(family(s))
                if index is not None:
                    positions.add(index)
    return {"exact":sorted(exact), "histories":sorted(ordered), "families":sorted(positions),
            "remaining":len(histories)-len(positions), "max_depth":longest,
            "prefix_counts":{str(k):v for k,v in sorted(prefix_counts.items())}}


class Opponents:
    """Independent random streams plus an optional persistent evaluation-only KataGo process."""

    def __init__(self, engine=None, workers=6):
        self.engine = engine
        self.workers = workers

    def __enter__(self):
        self.pool = ThreadPoolExecutor(self.workers)
        return self

    def __exit__(self, *exc):
        self.pool.shutdown()
        if self.engine:
            self.engine.close()

    def play(self, name, states, seeds):
        if name == "uct":
            library()
            return [(m,{"visits":v}) for m,v in self.pool.map(uct,states,seeds)]
        if name in ("kata8","kata64"):
            if not self.engine or self.engine.role != "evaluation":
                raise ValueError("Independent evaluator required")
            results = self.engine.batch(states, int(name[4:]), seeds)
            return [(x["move"],x) for x in results]
        return [(basic(name,s,seed),{}) for s,seed in zip(states,seeds,strict=True)]


def audit_opponent(state,name,move,d):
    """Check deterministic bot outputs and recorded engine decisions without a network call."""
    if name=="uct":
        visits = np.asarray(d["visits"])
        if (visits.shape!=state.legal.shape or not np.issubdtype(visits.dtype,np.integer)
                or (visits<0).any() or visits[~state.legal].any() or visits[move]!=visits.max()
                or visits.sum()!=DESIGN["evaluation"]["uct_simulations"]):
            raise ValueError("Invalid classical search evidence")
    elif name in ("kata8","kata64"):
        from .katago import decode, query

        q = d["query"]
        if q!=query(state,int(name[4:]),q["id"]) or not q["id"].endswith("-"+str(d["seed"])):
            raise ValueError("Mismatched engine input")
        reply = decode(state,q,d["response"])
        if reply["move"]!=move or any(d[k]!=v for k,v in reply.items()):
            raise ValueError("Mismatched engine decision")
    elif basic(name,state,d["seed"])!=move:
        raise ValueError("Mismatched fixed opponent move")


def audit_match(g,verify_opponents=False):
    """Verify game, points, side, turn count, move legality and search budget independently."""
    if g["moves"][:len(g["opening"])] != g["opening"]:
        raise ValueError("Opening was changed")
    if g["margin"] != verify_replay(g["size"],g["moves"]) or g["winner"] != int(np.sign(g["margin"])):
        raise ValueError("Corrupt score")
    if g["points"] != (1+g["winner"]*g["color"])/2:
        raise ValueError("Points do not agree with game")
    state = replay(g["size"],g["opening"])
    for move,d in zip(g["moves"][len(g["opening"]):], g["decisions"], strict=True):
        actor = state.turn==g["color"]
        expected = stable_seed(g["match_seed"],"player" if actor else "bot",len(state.moves))
        if d["seed"]!=expected or d["source"]!="evaluation":
            raise ValueError("Changed evaluation stream or source")
        # In a supplementary head-to-head game both roles are network players.
        if actor or g["opponent"]=="start":
            if d["role"] != ("player" if actor else "start") or d["legal"] != np.flatnonzero(state.legal).tolist():
                raise ValueError("Invalid actor or mask")
            key = "visits" if g["mode"] in ("puct","alphazero") else "policy"
            visits,policy = np.asarray(d["visits"]),np.asarray(d["policy"])
            if (d[key][move]!=max(d[key]) or visits.shape!=state.legal.shape or policy.shape!=visits.shape
                    or not np.issubdtype(visits.dtype,np.integer) or (visits<0).any() or visits[~state.legal].any()
                    or visits.sum()!=g["trials"] or policy[~state.legal].any() or (policy<0).any()
                    or not np.isclose(policy.sum(),1.) or not -1<=d["value"]<=1):
                raise ValueError("Decision differs from evaluation rule")
        elif d["role"] != g["opponent"]:
            raise ValueError("Missing opponent")
        elif verify_opponents:
            audit_opponent(state,g["opponent"],move,d)
        state = state.play(move)


class Evaluator:
    """Recover completed and partial batches by hashing the complete assignment before play."""

    def __init__(self, spec, player, bots, log, space):
        self.spec, self.player, self.bots, self.log, self.space = spec, player, bots, log, space
        self.folder = space.work/"match-cursor"
        self.header = self.folder/"identity.json"
        self.active = self.folder/"active.jsonl.zst"
        self.batch_id = 0
        self.scheduled = sum(len(matches(spec, c)) for _, c in stages(spec.job))
        self.done = 0
        self.points = 0.

    def identity(self):
        names = {c for _,c in stages(self.spec.job)}
        return {"spec":asdict(self.spec), "weights":{c:digest(self.space.weights(c)) for c in names},
                "openings":[list(x) for x in openings(self.spec)],"settings":SETTINGS,
                "engine":getattr(getattr(self.bots,"engine",None),"identity",None)}

    def batch(self, schedule, mode, checkpoint, hook):
        """One synchronous ply at a time. Every decision is labeled by side and role."""
        self.batch_id += 1
        path = self.folder/f"{self.batch_id:05d}.jsonl.zst"
        trials = self.spec.trials if mode in ("puct","alphazero") else 0
        schedule = [dict(g, mode=mode, checkpoint=checkpoint, trials=trials, batch=self.batch_id,
                         run_id=self.spec.job.run_id) for g in schedule]
        complete = path.exists()
        games = list(read_lines(path if complete else self.active)) if complete or self.active.exists() else []
        if games and any(any(g.get(k)!=v for k,v in row.items())
                         for g,row in zip(games,schedule,strict=True)):
            raise ValueError("Mismatched match resume")
        if not games:
            games = [dict(g, moves=g["opening"].copy(), decisions=[]) for g in schedule]
        start = mark = time.monotonic()
        elapsed = games[0].pop("elapsed_before_resume",0.)
        states = [replay(g["size"],g["moves"]) for g in games]

        def save_cursor():
            """The elapsed prefix belongs in the same atomic record as the match history."""
            if mode=="alphazero":
                sync_journal(self.log)
            games[0]["elapsed_before_resume"] = elapsed+time.monotonic()-start
            write_lines(self.active,games)
            games[0].pop("elapsed_before_resume")

        while not complete:
            active = [i for i,s in enumerate(states) if not s.done]
            if not active:
                break
            for player_turn in (False,True):
                # White players get the opponent's opening move first. Then batch all
                # surviving actors together, skipping games just ended by the opponent.
                group = [i for i in active if not states[i].done
                         and (states[i].turn==games[i]["color"])==player_turn]
                if not group:
                    continue
                batch = [states[i] for i in group]
                seeds = [stable_seed(games[i]["match_seed"],"player" if player_turn else "bot",
                                     len(states[i].moves)) for i in group]
                bot = games[group[0]]["opponent"]
                if player_turn:
                    choices = choose(batch,self.player.predict,seeds,mode,train=False,trials=self.spec.trials)
                    responses = [(d.move,record(d,s)) for d,s in zip(choices,batch,strict=True)]
                else:
                    responses = self.bots.play(bot,batch,seeds)
                for i,seed,(move,info) in zip(group,seeds,responses,strict=True):
                    g = games[i]
                    info.update(role="player" if player_turn else bot, seed=seed, source="evaluation")
                    g["decisions"].append(info)
                    g["moves"].append(move)
                    states[i] = states[i].play(move)
                    if states[i].done:
                        finish(g,states[i])
                        g["points"] = (1+g["winner"]*g["color"])/2
                i = group[0]
                self.log.emit("move", game=str(games[i]["match_seed"]), mode=mode, checkpoint=checkpoint,
                              opponent=bot, moves=games[i]["moves"].copy(), turn=batch[0].turn,
                              ply=len(games[i]["moves"]), board=batch[0].rows, last=responses[0][0],
                              prompt=responses[0][1].get("text",{}).get("prompt",batch[0].prompt),
                              action=coordinate(self.spec.size,responses[0][0]), **responses[0][1])
                # Every surviving game now awaits the other actor. Resume can infer that from color.
                if mode=="alphazero":
                    save_cursor()
                    if pause_requested(self.log):
                        raise Paused("evaluation ply")
            if mode!="alphazero":
                pause = pause_requested(self.log)
                if pause or time.monotonic()-mark > 300:
                    save_cursor()
                    mark = time.monotonic()
                if pause:
                    raise Paused("evaluation ply")
            hook("ply")
        for g in games:
            audit_match(g)
        if not complete:
            write_lines(path,games)
            write_json(self.folder/f"{self.batch_id:05d}.json", {"seconds":elapsed+time.monotonic()-start})
        if self.active.exists() and next(read_lines(self.active))["batch"] == self.batch_id:
            self.active.unlink()
        self.done += len(games)
        self.points += sum(g["points"] for g in games)
        self.log.emit("matches", checkpoint=checkpoint, mode=mode, opponent=games[0]["opponent"],
                      completed=self.done, scheduled=self.scheduled, batch_points=sum(g["points"] for g in games),
                      games=len(games), recovered=complete)
        hook("batch")
        return games

    def run(self, hook=lambda event:None):
        """Merge only validated batch files. Do not retain a whole study's decision trees in memory."""
        identity = self.identity()
        if self.header.exists() and read_json(self.header) != identity:
            raise ValueError("Changed evaluation inputs")
        write_json(self.header,identity)
        self.batch_id, self.done, self.points = 0,0,0.
        raw = self.space.raw
        sources = (g for p in sorted((raw/"blocks").glob("*.jsonl.zst")) for g in read_lines(p))
        audit = overlap(sources,openings(self.spec))
        scores, sensitivity, timing = {},{},{}
        for mode, name in stages(self.spec.job):
            self.player.reload(self.space.weights(name))
            plan = matches(self.spec,name)
            rows = []
            for opponent, group in groupby(plan, key=lambda g:g["opponent"]):
                for schedule in batched(group,self.spec.parallel):
                    t = time.monotonic()
                    games = self.batch(schedule,mode,name,hook)
                    key = f"{mode}-{name}-{opponent}"
                    timer = self.folder/f"{self.batch_id:05d}.json"
                    if not timer.exists():
                        write_json(timer, {"seconds":time.monotonic()-t})
                    timing[key] = timing.get(key,0.)+read_json(timer)["seconds"]
                    rows.extend({k:v for k,v in g.items() if k != "decisions"} for g in games)
            scores.setdefault(mode,{})[name] = aggregate(rows,plan)
            sensitivity.setdefault(mode,{})[name] = aggregate(rows,plan,audit["families"])
        if self.done != self.scheduled or (not self.spec.job.pilot and self.done != self.spec.job.games):
            raise ValueError("Evaluation count mismatch")
        records = raw/"matches.jsonl.zst"
        write_lines(records,(g for b in range(1,self.batch_id+1)
                             for g in read_lines(self.folder/f"{b:05d}.jsonl.zst")))
        def changes(panels):
            return {m:gains(d["start"]["panels"], d["final"]["panels"]) for m,d in panels.items()}
        summary = {"run_id":self.spec.job.run_id, "completed_at":now(), "scheduled":self.scheduled,
                   "executed":self.done, "scores":scores, "gains":changes(scores), "overlap":audit,
                   "sensitivity":sensitivity, "sensitivity_gains":changes(sensitivity), "timings":timing,
                   "seconds":sum(timing.values()),"matches_sha256":digest(records), "identity":identity}
        if hasattr(self.log,"meter"):
            summary["resources"] = self.log.meter.sample()
        write_json(raw/"evaluation.json",summary)
        self.log.emit("complete", games=self.done, scores=summary["gains"], seconds=summary["seconds"])
        return summary
