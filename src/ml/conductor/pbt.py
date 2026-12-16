"""Population-Based Training: exploit (copy the best) + explore (mutate).

Sits on top of the conductor's registry: each member is a registered agent
with a hyperparameter dict and a tracked fitness. Periodically (see
PBTManager.step), the bottom exploit_frac of sufficiently-trained members
copies the top member's checkpoint weights, adopts its hyperparameters,
and perturbs the numeric ones within their bounds -- the classic PBT loop.
Winners are never touched; exploit only fires when the winner beats the
loser by min_delta, so noise doesn't churn the population.

Checkpoint copy goes winner.checkpoint_path -> loser.checkpoint_path via
the registry (files may not exist yet for fresh members -- then only the
hyperparameters transfer, which is still a valid exploit step).
"""

import math
import os
import random
import shutil

from ml.ml_env import goal_reward
from torch_agents.checkpoint import read_format_metadata

# Hyperparameters the shipped plugins and trainers expose, with the range
# that keeps them meaningful. A blind multiplicative step is how gamma=0.99
# became 1.19; a key outside this table needs an explicit allowlist or a
# caller-supplied bound before PBT will touch it.
DEFAULT_BOUNDS = {
    "epsilon": (0.0, 1.0),
    "lr": (1e-6, 1.0),
    "gamma": (0.0, 0.999),
    "batch": (1, 4096),
    "learn_every": (1, 1024),
}


class PBTManager:
    """Exploit/explore loop over registry-backed population members."""

    def __init__(
        self,
        registry,
        metrics=None,
        exploit_frac=0.2,
        min_episodes=10,
        min_delta=0.01,
        perturb=(0.8, 1.2),
        mutate_keys=None,
        bounds=None,
        session_id=None,
    ):
        self.registry = registry
        self.metrics = metrics
        self.session_id = session_id
        self.exploit_frac = exploit_frac
        self.min_episodes = min_episodes
        self.min_delta = min_delta
        self.perturb = perturb
        self.mutate_keys = mutate_keys  # None = every key with a bound
        # key -> (low, high), inclusive. The known plugin keys are bounded by
        # default; a caller can tighten or extend the table.
        merged = dict(DEFAULT_BOUNDS)
        merged.update(bounds or {})
        for key, (lo, hi) in merged.items():
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError(f"bounds[{key!r}] must be a finite low <= high")
        self.bounds = {k: (float(lo), float(hi)) for k, (lo, hi) in merged.items()}
        self._members = (
            {}
        )  # agent_id -> {"hparams": dict, "fitness": float, "episodes": int}
        # Losers whose checkpoint holds a winner's copied weights but whose
        # restart has not consumed them yet. Their old task keeps training,
        # and its per-episode save must not overwrite the copy (#1808).
        self._pending = set()

    def register(self, agent_id, hparams=None):
        """Enroll a registered agent in the population.

        An existing member keeps its evolved genes and scores: a second
        run() on the same conductor is a continuation, not a fresh
        enrollment (#1766).
        """
        self._pending.discard(agent_id)
        if agent_id in self._members:
            return
        self._members[agent_id] = {
            "hparams": dict(hparams or {}),
            "fitness": float("-inf"),
            "episodes": 0,
        }

    def is_pending_exploit(self, agent_id):
        """True while a loser's copied weights await its restart (#1808)."""
        return agent_id in self._pending

    def exploit_done(self, agent_id):
        """The loser restarted: its checkpoint may be saved by the new task."""
        self._pending.discard(agent_id)

    def report(self, agent_id, fitness, episodes=1, vector=None):
        """Record an evaluation result (fitness = higher is better).

        When a per-step reward `vector` is supplied and the registry
        entry carries goal weights (#288), fitness becomes the
        goal-weighted dot product -- so selection ranks members by
        goal alignment, not raw scalar reward. Without a vector (or
        without entry goals) the raw fitness is kept, unchanged."""
        m = self._members.get(agent_id)
        if m is None or agent_id in self._pending:
            # A pending loser's old task still trains, but its episodes ran on
            # the pre-exploit genes: they must not re-score the copied ones
            # (#1861). Only the restarted task reports again after
            # exploit_done().
            return
        if vector is not None:
            entry = self.registry.get(agent_id)
            goal = entry.goal if entry is not None else None
            if goal:
                fitness = goal_reward(vector, goal)
        # A member is ranked by its mean over every reported episode, not by
        # the last sample: one lucky or unlucky episode must not decide an
        # exploit round, and min_delta is a margin on the mean (#1607).
        # A non-finite sample is environment output, not a reason to poison
        # the mean for the rest of the run (#1768): drop it, like the mixer.
        value = float(fitness)
        if not math.isfinite(value):
            return
        done = m["episodes"]
        if done <= 0:
            m["fitness"] = value
        else:
            # Incremental mean: the running total never multiplies a large
            # mean by a large count, so it cannot overflow to inf.
            mean = m["fitness"] + (value - m["fitness"]) * episodes / (done + episodes)
            if math.isfinite(mean):
                m["fitness"] = mean
        m["episodes"] = done + episodes

    def _log(self, event, **fields):
        """Write one population metric, best effort.

        A full disk or a locked segment must not end a PBT round; the
        conductor loop around it is guarded for the same reason (#2032).
        """
        if self.metrics is None:
            return
        try:
            self.metrics.log(event, **fields)
        except Exception:
            pass

    def prune(self, alive_ids):
        """Drop members whose agent is gone; return the removed ids.

        Membership is in memory only, so churn-killed agents would rank
        forever without this. Called by the conductor before each round.
        """
        alive = set(alive_ids)
        dropped = [aid for aid in self._members if aid not in alive]
        for aid in dropped:
            del self._members[aid]
            self._pending.discard(aid)
        if dropped:
            self._log("pbt_prune", agents=dropped, session_id=self.session_id)
        return dropped

    def drop(self, agent_id):
        """Forget a member this conductor no longer owns (#1862).

        prune() keeps a member while its registry row is alive, but a row a
        peer conductor reclaimed is alive without being ours; ranking or
        exploiting it would read and overwrite the peer's checkpoint.
        """
        self._members.pop(agent_id, None)
        self._pending.discard(agent_id)

    def hparams_for(self, agent_id):
        """Return a copy of an enrolled member's current hparams, else None."""
        m = self._members.get(agent_id)
        if m is None:
            return None
        return dict(m["hparams"])

    def mutate(self, hparams):
        """Perturb numeric hyperparameters by a uniform factor in range.

        mutate_keys wins when it is set: only those keys move, bounded or not.
        Without it, only a key with a bound moves. A bounded key is clamped
        back into its range, so a declared range is never exceeded.
        """
        out = dict(hparams)
        lo, hi = self.perturb
        for k, v in out.items():
            if isinstance(v, bool):
                continue
            if self.mutate_keys is not None and k not in self.mutate_keys:
                continue
            if self.mutate_keys is None and k not in self.bounds:
                continue
            if isinstance(v, float):
                value = v * random.uniform(lo, hi)
            elif isinstance(v, int):
                value = round(v * random.uniform(lo, hi))
            else:
                continue
            if k in self.bounds:
                low, high = self.bounds[k]
                if isinstance(v, int):
                    low, high = math.ceil(low), math.floor(high)
                    if low > high:
                        # The declared range holds no integer, so any clamp
                        # lands outside it (floor(high) is below low, #1812).
                        # Leave the key alone instead of violating the bound.
                        continue
                value = type(v)(min(max(value, low), high))
            out[k] = value
        return out

    def _copy_weights(self, winner_id, loser_id):
        """Copy the winner's checkpoint file onto the loser's. Returns True
        when a file actually transferred."""
        winner = self.registry.get(winner_id)
        loser = self.registry.get(loser_id)
        if not winner or not loser:
            return False
        src, dst = winner.checkpoint_path, loser.checkpoint_path
        # A resumed row may carry checkpoint=null (no saved weights yet):
        # there is nothing to copy onto, and dirname(None) would raise.
        if not src or not dst or not os.path.isfile(src):
            return False
        tmp = f"{dst}.tmp"
        try:
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            # Copy beside the target then replace atomically: a watcher or a
            # crash never sees a half-written checkpoint.
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            return True
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False

    def _same_checkpoint_format(self, winner_id, loser_id):
        """False when both checkpoints are readable and their formats differ.

                A PBT copy replaces the loser's file, so a winner saved under
                another contract (HER on, another obs width) would leave the loser
                unable to rebuild from what is now its own checkpoint (#2052). An
                unreadable file is no evidence of a mismatch and keeps the copy.
        <<<<<<< HEAD
                A metadata value with no single truth value, such as a multi-element
                tensor, is a mismatch: the copy cannot be verified (#2174). A field a
                legacy file lacks is unknown, not incompatible: the loser's loader
                accepts it, so the pair still copies (#2138).
        """
        winner = self.registry.get(winner_id)
        loser = self.registry.get(loser_id)
        if winner is None or loser is None:
            return True
        src, dst = winner.checkpoint_path, loser.checkpoint_path
        if not src or not dst or not (os.path.isfile(src) and os.path.isfile(dst)):
            return True
        src_meta = read_format_metadata(src)
        dst_meta = read_format_metadata(dst)
        if src_meta is None or dst_meta is None:
            return True
        if set(src_meta) != set(dst_meta):
            return False
        for key, src_value in src_meta.items():
            dst_value = dst_meta[key]
            if key == "format_version":
                # A payload without one is format 1 (_refusal).
                src_value = 1 if src_value is None else src_value
                dst_value = 1 if dst_value is None else dst_value
            elif src_value is None:
                # The winner is legacy: an absent optional field is what the
                # loser's loader already accepts (#2138).
                continue
            elif dst_value is None:
                # The loser's contract is unknown. Only a value a legacy file
                # would also carry is safe to impose on it (#2052).
                if key == "her" and src_value:
                    return False
                continue
            try:
                same = bool(src_value == dst_value)
            except (RuntimeError, ValueError):
                # "==" answered with a tensor or array, not a bool.
                return False
            if not same:
                return False
        return True

    def step(self):
        """One exploit/explore round. Returns the list of exploit ops:
        [{"loser": id, "winner": id, "hparams": {...}, "weights_copied": bool}]."""
        ranked = sorted(
            (
                (aid, m)
                for aid, m in self._members.items()
                if m["episodes"] >= self.min_episodes and m["fitness"] > float("-inf")
            ),
            key=lambda t: t[1]["fitness"],
        )
        if len(ranked) < 2:
            return []
        n = min(max(1, round(len(ranked) * self.exploit_frac)), len(ranked) // 2)
        ops = []
        for i in range(n):
            loser_id = ranked[i][0]
            winner_id = ranked[-1 - i][0]
            loser, winner = ranked[i][1], ranked[-1 - i][1]
            if winner["fitness"] <= loser["fitness"] + self.min_delta:
                continue
            loser_row = self.registry.get(loser_id)
            winner_row = self.registry.get(winner_id)
            if (
                loser_row is not None
                and winner_row is not None
                and loser_row.agent_type != winner_row.agent_type
            ):
                # A mixed population ranks across plugins, but copying a
                # torch checkpoint onto a linear row (or back) corrupts the
                # loser's file until its next save (#1951).
                continue
            if not self._same_checkpoint_format(winner_id, loser_id):
                # Two torch rows can still carry incompatible contracts
                # (#2052): the copy would overwrite the loser's checkpoint
                # with one its plugin refuses.
                continue
            new_hparams = self.mutate(winner["hparams"])
            copied = self._copy_weights(winner_id, loser_id)
            loser["hparams"] = new_hparams
            loser["episodes"] = 0  # re-prove after adopting new genes
            # The old mean described the old genes; start the mean over.
            loser["fitness"] = float("-inf")
            op = {
                "loser": loser_id,
                "winner": winner_id,
                "hparams": dict(new_hparams),
                "weights_copied": copied,
            }
            ops.append(op)
            # Freeze this loser's checkpoint saves until its restart: the
            # copy above is the weights it must come back with.
            self._pending.add(loser_id)
        if ops:
            self._log("pbt_exploit", ops=ops, session_id=self.session_id)
        return ops

    def snapshot(self):
        return {
            aid: {
                "fitness": m["fitness"],
                "episodes": m["episodes"],
                "hparams": dict(m["hparams"]),
            }
            for aid, m in self._members.items()
        }
