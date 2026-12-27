"""Alternating, restartable blocks of fixed-actor play and fixed-volume optimization."""
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .calibration import synchronize
from .records import (
    Paused,
    Snapshots,
    now,
    pause_requested,
    read_json,
    read_lines,
    sync_journal,
    write_json,
    write_lines,
)
from .registry import DATA, DESIGN, LOCAL, digest, stable_seed
from .rollout import new_games, play_batch, samples, select_games

BATCH = DESIGN["training"]["batch"]


@dataclass(frozen=True)
class Spec:
    """Immutable knobs for one run. Zero volume is reserved for timing calibration."""
    job: object
    size: int
    volume: int
    blocks: int = DESIGN["training"]["blocks"]
    parallel: int = 16
    micro: int = 4
    trials: int = DESIGN["search"]["simulations"]
    offload: bool = False

    def __post_init__(self):
        if (self.job.search=="alphazero") != (self.job.output=="language"):
            raise ValueError("Language actor requires AlphaZero search")
        if self.job.search not in ("puct","gumbel","alphazero") or self.trials < 1:
            raise ValueError("Reinforcement learning requires tree search in every self-play block")
        if self.volume < 0 or self.volume % BATCH or min(self.blocks,self.parallel,self.micro,self.trials) < 1:
            raise ValueError("Invalid training budget")
        if not self.job.pilot and (not self.volume or self.blocks != DESIGN["training"]["blocks"]
                                   or self.trials != DESIGN["search"]["simulations"]):
            raise ValueError("Study budget differs from registration")


@dataclass(frozen=True)
class Workspace:
    """Raw results live under results/. Local weights, checkpoints and cursors stay off git."""
    raw: Path
    work: Path

    @classmethod
    def for_job(cls, job):
        return cls(LOCAL/job.run_id, DATA/"runs"/job.run_id)

    def games(self, block):
        return self.raw/"blocks"/f"{block:02d}.jsonl.zst"

    def selected(self, block):
        return self.raw/"blocks"/f"{block:02d}.selection.json"

    def weights(self, name):
        return self.work/"exports"/f"{name}.safetensors"


class Runner:
    """The cursor and optimizer snapshot always describe the same completed update."""

    def __init__(self, spec, player, log, space=None, instructor=None):
        self.spec, self.job, self.player, self.log = spec, spec.job, player, log
        self.space = space or Workspace.for_job(spec.job)
        self.instructor = instructor
        self.saves = Snapshots(self.space.work/"recovery", str(stable_seed("train-v1", asdict(spec))))
        self.optimizer = self.player.optimizer(spec.offload)
        if self.job.block_one == "pure" and instructor is not None:
            raise ValueError("Do not attach a teacher to a self-play-only run")
        self.hook = lambda stage: None
        self.last = time.monotonic()
        self.timer = self.last
        self.cursor = {"block": 1, "phase": "collect", "games": [], "active": [],
                       "offset": 0, "updates": 0, "examples": 0, "metrics": [], "blocks": [],
                       "duration": 0., "reset_count": 0}

    def save(self):
        """Persist the in-progress game batch or update cursor plus both random generators."""
        synchronize()
        t = time.monotonic()
        self.cursor["duration"] += t - self.timer
        self.timer = t
        payload = {"progress": self.cursor, "model": self.player.weights(),
                   "optimizer": self.optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                   "journal_sequence": getattr(self.log, "events", 0)}
        if self.job.search=="alphazero":
            sync_journal(self.log)
        self.saves.save(payload)
        self.last = time.monotonic()
        self.log.emit("checkpoint", phase=self.cursor["phase"], block=self.cursor["block"],
                      updates=self.cursor["updates"], examples=self.cursor["examples"])

    def tick(self, stage):
        """Check time after each simultaneous ply and each optimizer step."""
        pause = pause_requested(self.log)
        # A single language turn can take minutes. Keep every observed move group and update.
        # The earlier timer allowed a restart to change play. See reports/reviews/56-language-resume.md.
        if self.job.search=="alphazero" or pause or time.monotonic() - self.last >= 480:
            self.save()
        if pause:
            raise Paused(stage)
        self.hook(stage)

    def start(self):
        """Restore exact parameters and progress or publish a local initialization snapshot."""
        saved = self.saves.restore()
        if saved is not None:
            self.cursor = saved["progress"]
            self.player.restore(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["cpu_rng"])
            if saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
            self.cursor["reset_count"] += 1
            self.log.emit("resumed", block=self.cursor["block"], phase=self.cursor["phase"],
                          updates=self.cursor["updates"], previous_sequence=saved["journal_sequence"])
        else:
            if (self.space.raw/"training.json").exists():
                raise RuntimeError("Completed run exists without local recovery, refusing overwrite")
            write_json(self.space.raw/"config.json", asdict(self.spec))
            self.player.export(self.space.weights("start"))
            self.save()
        if self.job.arm in ("N","S"):
            from .az_report import match_start

            match_start(digest(self.space.weights("start")))
        if self.job.run_id.startswith("dev-search-"):
            from .challenges import check_start, reference

            # Compare the exported initial player before any game, including on a restart.
            check_start(self.spec,reference(self.spec),digest(self.space.weights("start")))
        synchronize()
        self.timer = self.last = time.monotonic()

    def collect(self, source):
        """Keep the actor unchanged until complete games supply the block's labels."""
        c, spec = self.cursor, self.spec
        block = c["block"]
        if source != "pure":
            if self.instructor is None:
                raise RuntimeError("Expert required for this first block")
            self.instructor.on_batch = lambda: self.tick("teacher")
            games, ids = self.instructor.provide(spec, self.space)
        else:
            if self.job.search=="alphazero" and hasattr(self.player,"enable_recovery"):
                self.player.enable_recovery(self.space.work/"selfplay-replies")
            games = c["games"]
            shared = self.job.arm=="S" and block==1
            if shared:
                from . import az_shared

                if games or c["active"]:
                    raise ValueError("Unexpected additional first-block games")
                games = list(read_lines(az_shared.donor(az_shared.FIRST)))
                if sum(len(g["moves"]) for g in games)<spec.volume:
                    raise ValueError("Incomplete shared self-play block")
            count = sum(len(g["moves"]) for g in games)
            if shared:
                self.log.emit("collected",block=block,games=len(games),positions=count,goal=spec.volume,
                              shared=True)
            while not games or count < spec.volume:
                if not c["active"]:
                    c["active"] = new_games(spec, block, len(games))
                play_batch(c["active"], spec, block, self.player.predict, self.log, self.tick)
                count += sum(len(g["moves"]) for g in c["active"])
                games.extend(c["active"])
                c["active"] = []
                self.log.emit("collected", block=block, games=len(games), positions=count, goal=spec.volume)
            variable = self.job.search=="alphazero" or not spec.volume
            volume = count//BATCH*BATCH if variable else spec.volume
            if self.job.search=="alphazero":
                from .az_replay import draw, pool

                ids = draw(pool(self.space.raw,block,games),volume,self.job.seed,block,self.job.run_id)
            else:
                ids = select_games(games, volume, self.job.seed, block)
        if self.job.search=="alphazero":
            if source!="pure" or len(ids)<spec.volume:
                raise ValueError("Language player requires its own complete games")
        elif spec.volume and len(ids) != spec.volume:
            raise RuntimeError("Selection does not match registered volume")
        if self.job.arm=="S" and block==1:
            import shutil

            from . import az_shared
            from .records import atomic

            # Copy the exact compressed history, with original game IDs and no re-encoding.
            with atomic(self.space.games(block)) as tmp:
                shutil.copyfile(az_shared.donor(az_shared.FIRST),tmp)
                az_shared.verify_game_block(tmp)
        else:
            write_lines(self.space.games(block), games)
        write_json(self.space.selected(block), ids)
        c.update(phase="learn", games=[], active=[], offset=0,
                 raw_hash=digest(self.space.games(block)), selection_hash=digest(self.space.selected(block)))
        self.save()

    def learn(self, source):
        """Replay the exact block on disk. A resumed update begins at the next unused example."""
        c, spec = self.cursor, self.spec
        b = c["block"]
        if (digest(self.space.games(b)) != c["raw_hash"]
                or digest(self.space.selected(b)) != c["selection_hash"]):
            raise ValueError("Source data changed during recovery")
        games = list(read_lines(self.space.games(b)))
        ids = read_json(self.space.selected(b))
        replay = games
        if self.job.search=="alphazero":
            from .az_replay import draw, pool

            replay = pool(self.space.raw,b,games)
            if ids!=draw(replay,len(ids),self.job.seed,b,self.job.run_id):
                raise ValueError("Replay draw changed")
        rows = samples(replay, ids, source, terminal=self.job.arm=="S")
        for start in range(c["offset"], len(rows), BATCH):
            metrics = self.player.update(rows[start:start+BATCH], self.optimizer, spec.micro)
            c["offset"] += BATCH
            c["examples"] += BATCH
            c["updates"] += 1
            stats = {"block": b, "step": c["updates"], "examples": c["examples"], **metrics}
            c["metrics"].append(stats)
            self.log.emit("update", **stats, blocks=spec.blocks)
            self.tick("update")
        # Both language interfaces need distinct start, first-block and final exports.
        if b==1 and (self.job.arm in "ABCDEF" or self.job.output=="language") and self.job.start!="random":
            self.player.export(self.space.weights("first"))
        if b == spec.blocks:
            self.player.export(self.space.weights("final"))
        stats = {"block": b, "games": len(games), "source": source, "examples": len(rows),
                 "positions": sum(len(g["moves"]) for g in games),
                 "evaluations": sum(d.get("evaluations",0) for g in games for d in g["decisions"]),
                 "raw_sha256": c["raw_hash"], "selection_sha256": c["selection_hash"]}
        c.update(phase="collect" if b<spec.blocks else "complete", block=b+1, offset=0)
        synchronize()
        # The collection snapshot is included. Time the final block write separately as well.
        stats["seconds"] = c["duration"] + time.monotonic()-self.timer
        c["blocks"].append(stats)
        c["duration"] = 0.
        self.timer = time.monotonic()
        self.save()
        stats["seconds"] += time.monotonic()-self.timer
        self.timer = time.monotonic()
        write_json(self.space.raw/f"timing-{b:02d}.json", stats)
        self.log.emit("block", **stats, total_blocks=spec.blocks,
                      mean_length=stats["positions"]/len(games),
                      mean_reward=sum(row["outcome"] for row in rows)/len(rows) if rows else None,
                      mean_visited=(sum(sum(x>0 for x in d["visits"]) for g in games for d in g["decisions"])
                                    /stats["positions"] if source=="pure" else None))
        self.hook("block")

    def run(self):
        """Execute all phases. Reopening a completed snapshot performs no further updates."""
        self.start()
        c = self.cursor
        while c["phase"] != "complete":
            source = self.job.block_one if c["block"] == 1 else "pure"
            if c["phase"] == "collect":
                self.collect(source)
            if c["phase"] == "learn":
                self.learn(source)
        summary = {k:c[k] for k in ("updates","examples","metrics","reset_count")}
        summary["blocks"] = [read_json(self.space.raw/f"timing-{b['block']:02d}.json")
                             if (self.space.raw/f"timing-{b['block']:02d}.json").exists() else b
                             for b in c["blocks"]]
        summary.update(run_id=self.job.run_id, completed_at=now(),
                       seconds=sum(row["seconds"] for row in summary["blocks"]))
        if hasattr(self.log, "meter"):
            summary["resources"] = self.log.meter.sample()
        write_json(self.space.raw/"training.json", summary)
        self.log.emit("complete", updates=c["updates"], examples=c["examples"], seconds=summary["seconds"])
        return summary
