"""Agent churn: Poisson arrivals, geometric lifetimes, wave startup.

Agents arrive according to a Poisson process (rate = arrivals_per_minute).
Each tick also tops up toward the registry cap (at most top_up_per_tick),
so episode-driven deaths can't bleed the population below cap.
Each agent's lifetime is drawn from a geometric distribution (mean =
mean_lifetime_episodes) and counts COMPLETED EPISODES, not wall-clock
ticks -- an idle agent that never finishes episodes never ages. The
supervisor reports each completed episode via report_episode() (wired by
the conductor); without supervised tasks, lifetimes never expire.
Wave startup batches arrivals into waves for faster initial fill.
New spawns carry inheritable goal weights (#162 Phase 1): half fresh
Dirichlet samples, half mutations of recent goals (in-memory pool;
lineage files arrive in Phase 2).
"""

import asyncio
import random
import time
from collections import deque

from ml.conductor.registry_backend import RegistryBusy
from ml.ml_env import OFFSPRING_FRACTION, mutate_goal, sample_goal


def poisson_interval(rate_per_minute, rng=None):
    """Draw the next inter-arrival time (in seconds) for a Poisson process."""
    if rate_per_minute <= 0:
        return float("inf")
    return (rng or random).expovariate(rate_per_minute / 60.0)


def geometric_lifetime(mean_episodes, rng=None):
    """Draw an agent lifetime (in episodes) from a geometric distribution.

    A mean below one episode is clamped to one. Every draw below one lands
    on the same lifetime anyway, and 0 used to divide by zero at the first
    spawn when it reached Conductor(mean_lifetime_episodes=0).
    """
    mean = max(1.0, float(mean_episodes))
    return max(1, int((rng or random).expovariate(1.0 / mean)))


def wave_startup(count, wave_size, wave_delay_seconds, rng=None):
    """Generate per-agent waits for a wave-based startup.

    Yields DIFFERENTIAL delays (seconds to wait since the previous spawn),
    batched into waves -- callers simply ``await asyncio.sleep(delay)``
    per agent in order. Total startup is ~ the last wave's absolute time,
    not the sum (the old absolute yields were slept sequentially for a
    total of 212s at 50/10/2.0). Within a wave, agents stagger by a small
    jitter so they don't thundering-herd the server.
    wave_size: agents per wave
    wave_delay_seconds: delay between waves
    """
    rng = rng or random
    prev = 0.0
    for i in range(count):
        wave = i // wave_size
        delay = wave * wave_delay_seconds + rng.uniform(0, wave_delay_seconds * 0.3)
        # Baseline tracks the max so far, not the last value: intra-wave
        # jitter can decrease, and resetting to it would overshoot the
        # promised last-wave total.
        yield max(0.0, delay - prev)
        prev = max(prev, delay)


class ChurnManager:
    """Manages agent lifecycle: arrivals, deaths, wave startup.

    Replay mode (#1563) takes a recorded spawn sequence and a run seed:
    identity fields come from the sequence, and every random draw uses a
    stream derived from the seed and the agent id instead of the shared
    global one. The default constructor keeps the original behavior.
    """

    def __init__(
        self,
        registry,
        arrivals_per_minute=2.0,
        mean_lifetime_episodes=100,
        top_up_per_tick=1,
        replay=None,
        seed=None,
        trace=None,
    ):
        self.registry = registry
        self.arrivals_per_minute = arrivals_per_minute
        self.mean_lifetime_episodes = mean_lifetime_episodes
        # Spawn-to-target top-ups per tick (#214): episode-driven deaths
        # scale with episode throughput while the Poisson trickle is
        # wall-clock, so a fixed trickle converges below cap on fast
        # machines. 1/tick recovers up to 60/min -- fast against ~2/min
        # deaths, gentle against wave startup, no thundering herd.
        self.top_up_per_tick = max(0, top_up_per_tick)
        self._next_arrival = time.time()
        self._lifetimes = {}  # agent_id -> episodes_remaining
        self._recent_goals = deque(maxlen=50)  # (id, goal) parent pool
        # Replay: recorded spawn rows in order, consumed one churn tick at a
        # time. A record is {"tick", "agent_id", "agent_type", "goal",
        # "parent_id", "character"}; identity never comes from the RNG.
        self._replay = [dict(row) for row in replay] if replay else None
        self._replay_cursor = 0
        self._seed = seed
        self._tick = 0
        # Optional TraceWriter: each spawn is appended as one recorded row,
        # which is exactly the sequence a replay consumes.
        self._trace = trace
        # One stream for the churn's own draws (arrivals, goal choice), and
        # per-agent streams for lifetimes, so no other agent's interleaving
        # can shift a draw.
        self._rng = random.Random(f"churn:{seed}") if seed is not None else None

    def _agent_rng(self, agent_id):
        """A stream private to one agent, or None for the default path."""
        if self._seed is None:
            return None
        return random.Random(f"{self._seed}:{agent_id}")

    def tick(self, dt):
        """Advance the Poisson arrival clock, then top up toward cap.
        Returns newly arrived ids.

        Only arrivals are time-driven; deaths come from report_episode().
        (dt is accepted for API stability; the clock reads wall time.)
        """
        self._tick += 1
        if self._replay is not None:
            return self._replay_tick()
        now = time.time()
        arrived = []

        # Check for arrivals (skipped while the registry is full -- the
        # Poisson clock still advances so pressure resumes on room).
        if now >= self._next_arrival:
            self._next_arrival = now + poisson_interval(
                self.arrivals_per_minute, self._rng
            )
            if len(self.registry.alive_agents()) < self.registry.max_agents:
                try:
                    arrived.append(self._spawn_one())
                except RuntimeError:
                    pass  # filled between check and spawn; retry next tick

        # Spawn-to-target top-up: fill toward max_agents, rate-capped per
        # tick. Each spawn re-checks the cap and tolerates a full registry
        # like the Poisson path, so a mass-death tick refills gradually
        # instead of stampeding.
        for _ in range(self.top_up_per_tick):
            if len(self.registry.alive_agents()) >= self.registry.max_agents:
                break
            try:
                arrived.append(self._spawn_one())
            except RuntimeError:
                break  # filled between check and spawn; retry next tick

        # Prune lifetime rows for dead/gone agents (crashed tasks never
        # report episodes, so without this their rows grow forever).
        # NOTE: O(rows) registry lookups per tick; trivial at current
        # caps, but snapshot aliveness once outside the loop if
        # max_agents ever grows 10x.
        for aid in list(self._lifetimes):
            entry = self.registry.get(aid)
            if entry is None or not entry.alive:
                self._lifetimes.pop(aid, None)
            elif self._lifetimes[aid] <= 0:
                # An expiry a peer's lock refused waits here; retry it.
                self._expire(aid)

        return arrived

    def _replay_tick(self):
        """One churn tick of the recorded sequence (#1563).

        ``tick()`` counts calls and rows are stamped with the tick that just
        ran, so rows are consumed while their tick is at most ``_tick``. A
        row that cannot be replayed raises: a diverging trace must not
        silently drop spawns.
        """
        arrived = []
        while self._replay_cursor < len(self._replay):
            record = self._replay[self._replay_cursor]
            if int(record.get("tick", 0)) > self._tick:
                break
            self._replay_cursor += 1
            arrived.append(self._spawn_recorded(record))
        for aid in list(self._lifetimes):
            entry = self.registry.get(aid)
            if entry is None or not entry.alive:
                self._lifetimes.pop(aid, None)
            elif self._lifetimes[aid] <= 0:
                # An expiry a peer's lock refused waits here; retry it.
                self._expire(aid)
        return arrived

    @property
    def rng(self):
        """The churn's stream: its own under a seed, the global one otherwise."""
        return self._rng or random

    @property
    def replay_ticks(self):
        """How many churn ticks a recorded sequence covers (0 when live)."""
        if not self._replay:
            return 0
        return max(int(row.get("tick", 0)) for row in self._replay) + 1

    @property
    def replaying(self):
        """True while a recorded spawn sequence drives this churn."""
        return self._replay is not None

    def report_episode(self, agent_id, event=None):
        """Charge one completed episode against an agent's lifetime.

        Returns True when the lifetime expired (entry marked dead).
        Unknown or already-dead ids are ignored."""
        if agent_id not in self._lifetimes:
            return False
        self._lifetimes[agent_id] -= 1
        if self._lifetimes[agent_id] > 0:
            return False
        return self._expire(agent_id)

    def _expire(self, agent_id):
        """Mark an expired row dead, keeping it queued while a peer holds the lock.

        The supervisor swallows an exception from the episode hook, so a
        refused mark_dead used to leave the task running forever with its
        lifetime row already gone (#2141). The row stays at zero and tick()
        retries it.
        """
        entry = self.registry.get(agent_id)
        if entry is None:
            self._lifetimes.pop(agent_id, None)
            return True
        try:
            self.registry.mark_dead(agent_id)
        except RegistryBusy:
            return False
        self._lifetimes.pop(agent_id, None)
        return True

    def forget(self, agent_id):
        """Drop a row this conductor no longer owns (#1862)."""
        self._lifetimes.pop(agent_id, None)

    def seed_lifetime(self, agent_id):
        """Give an agent a fresh episode lifetime (also used on resume).

        Under a run seed the draw comes from the agent's own stream, so a
        lifetime is a function of the agent id instead of whatever else drew
        from the shared global stream first (#1563)."""
        self._lifetimes[agent_id] = geometric_lifetime(
            self.mean_lifetime_episodes, self._agent_rng(agent_id)
        )

    def _sample_goal(self):
        """Fresh Dirichlet goal, or a mutation of a recent one (offspring).

        Returns (goal, parent_id): parent_id names the mutated agent, or
        None for fresh samples. The pool holds (agent_id, goal) pairs so
        parentage survives to the lineage record (#293, slice 4/6).
        """
        rng = self.rng
        if self._recent_goals and rng.random() < OFFSPRING_FRACTION:
            parent_id, parent_goal = rng.choice(self._recent_goals)
            return mutate_goal(parent_goal, rng=rng), parent_id
        return sample_goal(rng=rng), None

    def _spawn_one(self, max_attempts=100):
        """Spawn a single agent with a random lifetime and goal weights.

        Ids are minted collision-proof (#277): a wider random space
        (6 digits, not 3) plus a retry-on-collision loop against the
        live registry. Same-millisecond bursts used to share the time
        prefix and collide on randint(0, 999); register() then returned
        the EXISTING entry, so the spawn silently reset a live agent's
        lifetime row and the top-up fill came up short. Exhaustion
        raises RuntimeError, which both tick paths already tolerate."""
        rng = self.rng
        for _ in range(max_attempts):
            agent_id = (
                f"agent_{int(time.time() * 1000) % 100000}"
                f"_{rng.randint(0, 999999):06d}"
            )
            if self.registry.get(agent_id) is None:
                break
        else:
            raise RuntimeError("could not mint a unique agent id")
        agent_type = rng.choice(["linear", "torch"])
        # Tuple unpack (#293 changed the shape: (goal, parent_id)).
        goal, parent_id = self._sample_goal()
        # Stable role name (#291, slice 2/6): the server-side character
        # for this incarnation. Freed by deaths (alloc skips live
        # holders), so respawns continue the same character. None when
        # the pool is full -- the conductor then logs in as agent_id.
        character = self.registry.alloc_character()
        self.registry.register(
            agent_id,
            agent_type,
            goal=goal,
            character=character,
            parent_id=parent_id,
        )
        # Lineage files at spawn (#293): goal.json + parent now; the ckpt
        # copy lands on the next registry.save() once training has written
        # a checkpoint file.
        try:
            self.registry.save_lineage(agent_id)
        except OSError as e:
            # Best-effort persistence like the periodic snapshot: a full or
            # locked disk must not end the run before its report (#1952).
            print(f"[churn] lineage write for {agent_id} failed ({e}); continuing")
        self.seed_lifetime(agent_id)
        self._recent_goals.append((agent_id, goal))
        self._record_spawn(agent_id, agent_type, goal, parent_id, character)
        return agent_id

    def _record_spawn(self, agent_id, agent_type, goal, parent_id, character):
        """Append one spawn row to the record trace, if one is attached.

        ``tick()`` counts calls, so during call N the tick that just ran is
        N-1: the row is stamped with that tick, which is the tick replay
        consumes it on.
        """
        if self._trace is None:
            return
        self._trace.append(
            {
                "tick": max(0, self._tick - 1),
                "kind": "spawn",
                "agent_id": agent_id,
                "agent_type": agent_type,
                "goal": goal,
                "parent_id": parent_id,
                "character": character,
            }
        )

    def _spawn_recorded(self, record):
        """Spawn the agent one recorded row describes, with no RNG identity.

        Goal, type, character and id all come from the trace, and the only
        draw left is the lifetime, which is per-agent deterministic (#1563).
        """
        agent_id = str(record.get("agent_id") or "")
        if not agent_id:
            raise RuntimeError("recorded spawn has no agent id")
        if self.registry.get(agent_id) is not None:
            raise RuntimeError(f"recorded agent {agent_id} is already registered")
        goal = record.get("goal")
        self.registry.register(
            agent_id,
            record.get("agent_type") or "linear",
            goal=goal,
            character=record.get("character"),
            parent_id=record.get("parent_id"),
        )
        self.seed_lifetime(agent_id)
        if goal:
            self._recent_goals.append((agent_id, goal))
        return agent_id

    async def wave_fill(self, target_count, wave_size=10, wave_delay=5.0):
        """Fill up to target_count agents using wave startup.

        Async (awaitable) so it never blocks the event loop -- the old
        blocking time.sleep version is gone (see #48)."""
        current = len(self.registry.alive_agents())
        needed = max(0, target_count - current)
        for delay in wave_startup(needed, wave_size, wave_delay, self._rng):
            await asyncio.sleep(delay)
            self._spawn_one()
        return needed
