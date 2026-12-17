"""Training-health unit tests: #418 reset-retry + logging, #417 spawn
spread. Exploration itself is paid once, by RND curiosity -- these tests
pin that the trainers do not carry a second novelty signal. No live server
and no torch needed for the env-side halves.

Run from the repo root:  python tests/test_training_health.py
"""

import asyncio
import contextlib
import io
import math
import os
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
sys.path.insert(
    0,
    os.path.join(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        ),
        "ml",
    ),
)

from ml_env import (
    ACTIONS,
    CONNECTION_ERRORS,
    TextMMOEnv,
    reachable_path,
    reset_with_retry,
    safe_spread_rooms,
)

import ml_env  # noqa: E402
import server as srv  # noqa: E402

# --- #418: reset() retries are logged, bounded, and stoppable ----------------


class _FlakyEnv:
    """Raises `failures` connection errors, then hands back a room obs."""

    def __init__(self, failures, exc=ConnectionError):
        self.failures = failures
        self.exc = exc
        self.attempts = 0
        self.resets = 0

    async def reset(self):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.exc("socket gone")
        self.resets += 1
        return {"room_id": "town_square"}


async def _retry_recovers():
    slept = []

    async def _sleep(delay):
        slept.append(delay)

    seen = []
    env = _FlakyEnv(2)
    obs = await reset_with_retry(
        env,
        name="Torch0",
        backoff_base=1.0,
        on_retry=lambda a, d, e: seen.append((a, d)),
        sleep=_sleep,
    )
    assert obs["room_id"] == "town_square"
    assert env.resets == 1, env.resets
    assert env.attempts == 3, env.attempts
    assert [a for a, _ in seen] == [1, 2], seen
    # Exponential, and it does not grow forever: attempt 3 would be 4.0s.
    assert [d for _, d in seen] == [1.0, 2.0], seen
    assert slept == [1.0, 2.0], slept


asyncio.run(_retry_recovers())
print("RESET_RETRY_OK")


async def _retry_backoff_cap():
    delays = []
    env = _FlakyEnv(6)
    await reset_with_retry(
        env,
        name="Torch1",
        backoff_base=1.0,
        backoff_max=4.0,
        on_retry=lambda a, d, e: delays.append(d),
        sleep=lambda d: asyncio.sleep(0),
    )
    assert delays == [1.0, 2.0, 4.0, 4.0, 4.0, 4.0], delays


asyncio.run(_retry_backoff_cap())
print("RESET_BACKOFF_CAP_OK")


async def _jitter_stays_under_cap():
    # Jitter is a fleet stagger, not an exemption from the cap: 60.5s of
    # "capped" backoff is not capped.
    delays = []
    env = _FlakyEnv(8)
    await reset_with_retry(
        env,
        name="Torch4",
        backoff_base=1.0,
        backoff_max=4.0,
        jitter=0.5,
        on_retry=lambda a, d, e: delays.append(d),
        sleep=lambda d: asyncio.sleep(0),
    )
    assert delays == [1.5, 2.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0], delays
    assert max(delays) <= 4.0, delays


asyncio.run(_jitter_stays_under_cap())
print("RESET_JITTER_CAP_OK")


async def _retry_propagates_bugs():
    env = _FlakyEnv(1, exc=RuntimeError)
    try:
        await reset_with_retry(env, name="Torch2", sleep=lambda d: asyncio.sleep(0))
    except RuntimeError:
        pass
    else:
        raise SystemExit("FAIL: non-connection error was swallowed by the retry")


asyncio.run(_retry_propagates_bugs())
print("RESET_BUG_PROPAGATES_OK")


async def _retry_stops_when_asked():
    slept = []

    async def _sleep(delay):
        slept.append(delay)

    env = _FlakyEnv(99)
    try:
        await reset_with_retry(
            env,
            name="Torch3",
            on_retry=lambda a, d, e: None,
            should_stop=lambda: True,
            sleep=_sleep,
        )
    except ConnectionError:
        pass
    else:
        raise SystemExit("FAIL: retry loop ignored should_stop")
    assert env.attempts == 1, env.attempts
    assert slept == [], slept


asyncio.run(_retry_stops_when_asked())
print("RESET_STOPS_OK")


# --- #418: the connection-error tuple covers the paths that actually fire ---

assert ConnectionError in CONNECTION_ERRORS
assert OSError in CONNECTION_ERRORS
assert asyncio.TimeoutError in CONNECTION_ERRORS
try:
    import websockets

    assert websockets.ConnectionClosed in CONNECTION_ERRORS
except ImportError:
    raise SystemExit("FAIL: websockets missing, ConnectionClosed untestable") from None
print("CONNECTION_ERRORS_OK")


# --- #420: step() absorbs the whole tuple, so a dead socket is done, not a
# crash. Before this, only ConnectionClosed was caught and an OSError out of
# _send propagated into the trainer's step handler instead.


async def _step_survives_dead_socket():
    class _DeadSocket:
        async def send(self, _payload):
            raise OSError("write on closed transport")

    env = TextMMOEnv("StepDead")
    env.step_delay = 0
    env.ws = _DeadSocket()
    env._state = env._build_obs() and env._state
    _, _, done, _info = await env.step(ACTIONS.index("look"))
    assert done is True, "a refused write must end the episode, not raise"

    env.ws = None
    # A send on the None socket a failed reconnect leaves behind raised
    # AttributeError, which read like a bug in the caller and raced past
    # every connection-error handler. _send now raises ConnectionError.
    env._state["room_id"] = "town_square"
    obs, _, done, _ = await env.step(ACTIONS.index("look"))
    assert done is True, "a send with no socket must end the episode"
    assert obs["room_id"]


asyncio.run(_step_survives_dead_socket())
print("STEP_SURVIVES_DEAD_SOCKET_OK")


# --- #417: walk routing honours directed edges -------------------------------

_ROOMS = {
    "a": {"exits": {"north": "b", "south": "c"}},
    "b": {"exits": {"south": "a"}},
    "c": {"exits": {"east": "d"}},
    "d": {"exits": {"up": "c"}},  # one-way back: a naive symmetric BFS lies
}

assert reachable_path(_ROOMS, "a", "a") == []
assert reachable_path(_ROOMS, "a", "b") == ["north"]
assert reachable_path(_ROOMS, "a", "d") == ["south", "east"]
assert reachable_path(_ROOMS, "b", "d") == ["south", "south", "east"]
# d -> a would need d's "up" to be a two-way edge; it is not.
assert reachable_path(_ROOMS, "d", "a") is None
assert reachable_path(_ROOMS, "a", "nowhere") is None
# Real world: the #415 escape shafts walk straight out of the depths and no
# room has the opposite-label edge back -- a symmetric BFS would invent one.
_OPPOSITE = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
    "up": "down",
    "down": "up",
}


def _shaft(shaft_room, direction):
    dest = srv.ROOMS[shaft_room]["exits"][direction]
    assert reachable_path(srv.ROOMS, shaft_room, dest) == [direction]
    assert srv.ROOMS[dest]["exits"].get(_OPPOSITE[direction]) != shaft_room
    return dest


assert _shaft("burial_chamber", "up") == "graveyard"
assert _shaft("bone_pit", "up") == "graveyard"
assert _shaft("deep_catacombs", "south") == "graveyard"
assert _shaft("forge", "south") == "artisan_row"
print("REACHABLE_PATH_OK")


# --- #417: the spread pool is safe, walkable, and not the start room only ----

pool = safe_spread_rooms()
assert len(pool) >= 8, pool
assert len(set(pool)) == len(pool), pool
assert pool == sorted(pool), pool
assert srv.START_ROOM in pool
assert not any(srv.dungeon_for_room(r) for r in pool), pool
hostile_rooms = {v.get("room") for v in srv.WORLD["npcs"].values() if v.get("hostile")}
assert not (set(pool) & hostile_rooms), set(pool) & hostile_rooms
for room in pool:
    assert room in srv.ROOMS, room
    assert reachable_path(srv.ROOMS, srv.START_ROOM, room) is not None, room
    # Every pooled room must actually be walkable to, or a trainee spends
    # its first steps failing a move it can never make.
    assert srv.ROOMS[room]["exits"], room
# And walkable without crossing a hostile room, which the spawn walk now
# refuses: a pool entry behind one would strand its trainee in the start room.
_blocked = ml_env.hostile_room_ids()
for room in pool:
    assert (
        reachable_path(srv.ROOMS, srv.START_ROOM, room, blocked=_blocked) is not None
    ), f"spawn room {room} is behind a hostile transit"
print("SAFE_SPREAD_ROOMS_OK")


def test_spawn_room_validation():
    for bad in ("nowhere", "dungeon_entrance", 7):
        try:
            TextMMOEnv("SpawnBad", spawn_room=bad)
        except ValueError:
            pass
        else:
            raise SystemExit(f"FAIL: accepted spawn_room={bad!r}")
    env = TextMMOEnv("SpawnNone")
    assert env.spawn_room is None
    assert env.walked_rooms == []
    env = TextMMOEnv("SpawnOk", spawn_room="market")
    assert env.spawn_room == "market"
    # Default (None) is today's behavior: the server's placement stands.
    assert TextMMOEnv("SpawnDefault").spawn_room is None


test_spawn_room_validation()
print("SPAWN_ROOM_VALIDATION_OK")


# --- #417: _walk_to is best effort and records the rooms it used -------------


async def _walk_to_checks():
    # Toy map: every real room is reachable from town_square, so the
    # unreachable-target branch needs a map of its own.
    real_rooms = srv.ROOMS
    try:
        srv.ROOMS = {
            "town_square": {"exits": {"west": "market"}},
            "market": {"exits": {"west": "town_square"}},
            "island": {"exits": {}},
        }
        env = TextMMOEnv("WalkTest", spawn_room="market")
        env.step_delay = 0
        env._state["room_id"] = "town_square"
        sent = []

        async def _fake_send(cmd, **kwargs):
            sent.append((cmd, kwargs))
            room = env._state["room_id"]
            dest = srv.ROOMS[room]["exits"].get(kwargs.get("dir"))
            env._state["room_id"] = dest or "still_here"

        env._send = _fake_send
        assert await env._walk_to("market") is True
        assert sent == [("move", {"dir": "west"})], sent
        assert env.walked_rooms == ["town_square", "market"], env.walked_rooms

        # Unreachable target: no moves attempted, honest False, and the room
        # it did stand in is still recorded.
        sent.clear()
        env._state["room_id"] = "market"
        assert await env._walk_to("island") is False
        assert sent == [], sent
        assert env.walked_rooms == ["market"], env.walked_rooms

        # Already there: no walk, no rooms claimed beyond the current one.
        env.walked_rooms = []
        env._state["room_id"] = "market"
        assert await env._walk_to("market") is True
        assert sent == [] and env.walked_rooms == ["market"], env.walked_rooms

        # A hostile transit room is avoided even when it is the shortest
        # route: crossing it costs a tick of every resident's damage.
        srv.ROOMS = {
            "a": {"exits": {"east": "bridge", "north": "safe1"}},
            "bridge": {"exits": {"east": "target"}},
            "safe1": {"exits": {"east": "safe2"}},
            "safe2": {"exits": {"east": "target"}},
            "target": {"exits": {}},
        }
        real_hostiles = ml_env.hostile_room_ids
        ml_env.hostile_room_ids = lambda: {"bridge"}
        try:
            env = TextMMOEnv("WalkHostile", spawn_room="target")
            env.step_delay = 0
            env._state["room_id"] = "a"
            sent = []

            async def _hostile_send(cmd, **kwargs):
                sent.append(kwargs.get("dir"))
                room = env._state["room_id"]
                env._state["room_id"] = srv.ROOMS[room]["exits"].get(
                    kwargs.get("dir"), room
                )

            env._send = _hostile_send
            assert await env._walk_to("target") is True
            assert sent == ["north", "east", "east"], sent
            assert env.walked_rooms == [
                "a",
                "safe1",
                "safe2",
                "target",
            ], env.walked_rooms
        finally:
            ml_env.hostile_room_ids = real_hostiles
    finally:
        srv.ROOMS = real_rooms

    # The real map: town_square -> market is a single westward hop.
    env = TextMMOEnv("WalkReal", spawn_room="market")
    env.step_delay = 0
    env._state["room_id"] = "town_square"
    moves = []

    async def _real_send(cmd, **kwargs):
        moves.append(kwargs.get("dir"))
        room = srv.ROOMS[env._state["room_id"]]["exits"]
        env._state["room_id"] = room.get(kwargs.get("dir"), env._state["room_id"])

    env._send = _real_send
    assert await env._walk_to("market") is True
    assert moves == ["west"], moves
    assert env.walked_rooms == ["town_square", "market"], env.walked_rooms


asyncio.run(_walk_to_checks())
print("WALK_TO_OK")


async def _walk_to_death_checks():
    # A death mid-walk respawns at the start room; the plan must be
    # recomputed from there instead of following the stale one.
    real_rooms = srv.ROOMS
    try:
        srv.ROOMS = {
            "a": {"exits": {"east": "b"}},
            "b": {"exits": {"east": "c"}},
            "c": {"exits": {"east": "target"}},
            "target": {"exits": {}},
        }
        env = TextMMOEnv("WalkDeath", spawn_room="target")
        env.step_delay = 0
        env._state["room_id"] = "b"
        sent = []

        async def _dying_send(cmd, **kwargs):
            sent.append(kwargs.get("dir"))
            if len(sent) == 1:
                env._state["room_id"] = "a"  # died, respawned at the start room
                return
            room = env._state["room_id"]
            env._state["room_id"] = srv.ROOMS[room]["exits"].get(
                kwargs.get("dir"), room
            )

        env._send = _dying_send
        assert await env._walk_to("target") is True
        # The stale plan sent two east moves and ended back at b.
        assert sent == ["east"] * 4, sent
        assert env._state["room_id"] == "target"
    finally:
        srv.ROOMS = real_rooms


asyncio.run(_walk_to_death_checks())
print("WALK_TO_DEATH_OK")


try:
    import torch
except ImportError:
    print("TORCH_MISSING: skipping torch_farm/dqn_agent assertions")
else:
    sys.path.insert(
        0,
        os.path.join(
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
            ),
            "torch_agents",
        ),
    )
    from dqn_agent import OBS_SIZE, TorchDQNAgent
    from torch_farm import Runner, TorchFarm, _is_crash, _is_stop, parse_args

    # The spawn spread is the whole of #417 now: exploration is paid once, by
    # RND, so the trainers must not carry a second novelty signal.
    agent = TorchDQNAgent(name="HealthTest", spawn_room="market")
    assert agent.spawn_room == "market"
    assert not hasattr(agent, "discovery_bonus"), "discovery bonus must be gone"
    assert not hasattr(agent, "explore_bonus"), "explore_bonus must be gone"
    blob_path_probe = os.path.join(tempfile.gettempdir(), "health_probe.pt")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "w.pt")
        agent.save_weights(path)
        blob = torch.load(path, weights_only=True)
        assert "discovered_rooms" not in blob, "ledger key left in the checkpoint"
        fresh = TorchDQNAgent(name="HealthTest2")
        assert fresh.load_weights(path) is True
        assert fresh.spawn_room is None
        # A checkpoint written while the ledger existed still loads: the
        # field is ignored, not required.
        legacy = os.path.join(tmp, "legacy.pt")
        stale = dict(blob)
        stale["discovered_rooms"] = ["town_square", "market"]
        torch.save(stale, legacy)
        old = TorchDQNAgent(name="HealthTest3")
        assert old.load_weights(legacy) is True
        # #1422: storages in a checkpoint can live on another device (a
        # CUDA-trained file on a CPU host), so the load must map them onto
        # this agent's device instead of letting torch pick the saved one.
        seen = {}
        real_load = torch.load

        def _spy(path, *a, **kw):
            seen.update(kw)
            return real_load(path, *a, **kw)

        mapped = TorchDQNAgent(name="HealthTest4")
        torch.load = _spy
        try:
            assert mapped.load_weights(path) is True
        finally:
            torch.load = real_load
        assert seen.get("map_location") == mapped.device, seen
    print("TORCH_NO_SECOND_EXPLORATION_OK")

    class _Args:
        agents = 4
        name_prefix = "TorchHealth"
        url = "ws://localhost:1"
        steps = 10
        save_every = 5
        weights = os.path.join(tempfile.gettempdir(), "health_weights.json")
        best_weights = os.path.join(tempfile.gettempdir(), "health_best.json")
        rnd_lambda = 1.0
        rnd_lambda_min = 0.1
        rnd_decay_steps = 100000
        rnd_lr = 1e-3
        spawn_spread = True
        td_norm = True
        td_clip = 5.0
        reward_formula = None

    farm = TorchFarm(_Args())
    assert farm.spawn_rooms, "spread pool empty with --spawn-spread on"
    assert len(farm.spawn_rooms) == len(safe_spread_rooms())
    targets = [farm.spawn_room_for(i) for i in range(4)]
    assert all(t in farm.spawn_rooms for t in targets), targets
    # Index-based, not random: a relaunched farm spreads the same way.
    assert targets == [farm.spawn_room_for(i) for i in range(4)]
    # Sixteen trainees, 16 names: the pool must actually spread them.
    wide = [farm.spawn_room_for(i) for i in range(16)]
    assert len(set(wide)) == min(16, len(farm.spawn_rooms)), wide
    assert not hasattr(farm.runners if farm.runners else Runner(0, farm), "discovered")

    _Args.spawn_spread = False
    farm_off = TorchFarm(_Args())
    assert farm_off.spawn_rooms == []
    assert farm_off.spawn_room_for(3) is None
    assert Runner(0, farm_off).spawn_room is None
    assert Runner(0, farm).spawn_room in farm.spawn_rooms

    # A clean stop is not a crash. task.cancel() in the finally block
    # reaches the gather as CancelledError; counting it deflated
    # runners_alive on every tidy exit. A connection error is no longer a
    # stop by type: CONNECTION_ERRORS includes OSError, so a failed weight
    # write or run record used to read as a clean stop (#1416).
    assert _is_stop(asyncio.CancelledError()) is True
    assert _is_crash(asyncio.CancelledError()) is False
    assert _is_stop(ConnectionError("stopped")) is False
    assert _is_crash(ConnectionError("stopped")) is True
    assert _is_stop(PermissionError(13, "weights file held open")) is False
    assert _is_crash(PermissionError(13, "weights file held open")) is True
    assert _is_stop(RuntimeError("bad state")) is False
    assert _is_crash(RuntimeError("bad state")) is True
    assert _is_crash(ValueError("bad obs")) is True
    assert _is_crash(None) is False
    print("TORCH_SHUTDOWN_CLASSIFY_OK")

    _argv = sys.argv
    try:
        sys.argv = ["torch_farm.py", "--agents", "2"]
        assert parse_args().spawn_spread is True
        sys.argv = ["torch_farm.py", "--no-spawn-spread"]
        assert parse_args().spawn_spread is False
        # #416b is on by default and switchable off in one flag.
        sys.argv = ["torch_farm.py", "--agents", "2"]
        assert parse_args().td_norm is True
        assert parse_args().td_clip == 5.0
        sys.argv = ["torch_farm.py", "--no-td-norm", "--td-clip", "3"]
        assert parse_args().td_norm is False
        assert parse_args().td_clip == 3.0
        sys.argv = ["torch_farm.py", "--agents", "2", "--noop-penalty", "0.25"]
        assert parse_args().noop_penalty == 0.25
        sys.argv = ["torch_farm.py", "--agents", "2"]
        assert parse_args().noop_penalty == 0.0
        sys.argv = ["torch_farm.py", "--td-clip", "0"]
        try:
            parse_args()
        except SystemExit:
            pass
        else:
            raise SystemExit("FAIL: --td-clip 0 accepted; it would divide by zero")
        # The removed flag must not linger as a silent no-op.
        sys.argv = ["torch_farm.py", "--explore-bonus", "0.2"]
        try:
            parse_args()
        except SystemExit:
            pass
        else:
            raise SystemExit("FAIL: --explore-bonus still accepted after removal")
    finally:
        sys.argv = _argv
    print("TORCH_FARM_SPREAD_OK")

    # #416b: per-batch advantage normalization + clipping. The defining
    # property is scale invariance: making the reward 100x worse must not
    # make the update 100x bigger. That is the whole point of conditioning
    # a 14:1 death:kill signal, so test the property, not magic numbers.
    def _agent(**kw):
        # Identical init across instances so losses are comparable.
        torch.manual_seed(0)
        return TorchDQNAgent(name="NormProbe", **kw)

    def _fill(agent, reward_list):
        """Store exactly one minibatch so learn() always samples all of it."""
        for i, r in enumerate(reward_list):
            s = [0.0] * OBS_SIZE
            s[i % 7] = 1.0
            agent.store(
                {
                    "state": s,
                    "action": i % 3,
                    "reward": r,
                    "next_state": s,
                    "done": 1.0 if i % 6 == 0 else 0.0,
                    "gold": 0.0,
                    "loot": 0.0,
                    "market": 0.0,
                    "quest_reward": 0.0,
                    "quest_intrinsic": 0.0,
                    "rnd_bonus": 0.0,
                }
            )

    n = 32
    small = [-50.0] + [0.0] * (n - 1)  # one death among many ordinary steps
    huge = [-5000.0] + [0.0] * (n - 1)  # same shape, 100x the punishment

    a = _agent(td_norm=True, td_clip=5.0)
    _fill(a, small)
    la = a.learn()
    b = _agent(td_norm=True, td_clip=5.0)
    _fill(b, huge)
    lb = b.learn()
    c = _agent(td_norm=False)
    _fill(c, small)
    lc = c.learn()
    d = _agent(td_norm=False)
    _fill(d, huge)
    ld = d.learn()
    for x in (la, lb, lc, ld):
        assert x["td"] is not None, "minibatch should have been trainable"

    # Scale invariance: the normalized fit barely notices a 100x worse reward.
    assert abs(la["td"] - lb["td"]) < 1e-4 * max(
        1.0, la["td"]
    ), f"normalized loss should be scale-invariant: {la['td']} vs {lb['td']}"
    # The unnormalized fit feels it: this is the gradient blow-up #416 hit.
    assert (
        ld["td"] > 50 * lc["td"]
    ), f"unnormalized loss should track reward scale: {lc['td']} vs {ld['td']}"
    # Clipping binds on the outlier and reports its share.
    assert la["adv_clip_frac"] > 0.0, "one death among 32 must trip the clip"
    assert lb["adv_clip_frac"] >= la["adv_clip_frac"], "bigger spike, no less clipping"
    assert (
        lc["adv_clip_frac"] == 0.0 and ld["adv_clip_frac"] == 0.0
    ), "clipping must be inert when td_norm is off"
    assert (
        lc["adv_scale"] == 1.0 and ld["adv_scale"] == 1.0
    ), "adv_scale must report 1.0 (unconditioned) when td_norm is off"
    assert (
        lb["adv_scale"] > 50 * lc["adv_scale"]
    ), "adv_scale must report the real raw residual spread"

    # Known cost, pinned on purpose: normalizing also amplifies residual
    # noise when there is no real signal, so an all-zero batch is not inert.
    # The clip is what keeps that bounded -- at td_clip=5 the Huber term
    # cannot exceed 4.5, so noise-driven updates stay small and tunable.
    e = _agent(td_norm=True, td_clip=5.0)
    _fill(e, [0.0] * n)
    le = e.learn()
    f = _agent(td_norm=False)
    _fill(f, [0.0] * n)
    lf = f.learn()
    assert le["td"] is not None and lf["td"] is not None
    assert le["td"] < 4.5, f"clip must bound noise amplification, got {le['td']}"
    assert le["td"] > lf["td"], "normalizing does amplify pure noise; expected"

    # #416b send-back: the unbiased-std NaN. std() divides by n-1, so a
    # minibatch of one returns NaN and that NaN lands in the weights. Pin
    # the guard at the size that used to break it, and assert finiteness
    # rather than a value.
    g = _agent(td_norm=True, td_clip=5.0, batch_size=1)
    _fill(g, [-50.0])
    lg = g.learn()
    assert lg["td"] is not None, "single-sample minibatch should still train"
    assert math.isfinite(lg["td"]), f"batch of 1 must not NaN: {lg['td']}"
    assert math.isfinite(lg["adv_scale"]), "adv_scale must be finite at batch 1"

    # Degenerate batch: identical transitions make every residual equal, so
    # the population std is 0. Centering would divide by ~0 and zero out the
    # common-mode shift, which is real signal; the guard keeps the raw
    # residual (clipped) instead. Loss must be finite AND non-zero.
    #
    # Note the batch is NOT numerically identical: float32 rounding across
    # 8 rows of a -5000 residual leaves a spread of ~5e-4. The guard has to
    # be relative to the residual level or it never fires here, which is why
    # the assertions below are on clip_frac and the Huber bound rather than
    # on adv_scale (1.0 == took the fallback, not standardized).
    def _fill_uniform(agent, reward, n=8):
        for _ in range(n):
            s = [0.0] * OBS_SIZE
            s[0] = 1.0
            agent.store(
                {
                    "state": s,
                    "action": 0,
                    "reward": reward,
                    "next_state": s,
                    "done": 1.0,
                    "gold": 0.0,
                    "loot": 0.0,
                    "market": 0.0,
                    "quest_reward": 0.0,
                    "quest_intrinsic": 0.0,
                    "rnd_bonus": 0.0,
                }
            )

    h = _agent(td_norm=True, td_clip=5.0, batch_size=8)
    _fill_uniform(h, 0.0)
    lh = h.learn()
    assert lh["td"] is not None and math.isfinite(lh["td"]), f"zero-std: {lh['td']}"
    assert lh["td"] > 1e-6, "zero-std batch must keep its common-mode signal"

    # The same guard still honours the clip: a large uniform residual is
    # bounded by td_clip, so a degenerate batch cannot become the new
    # gradient blow-up this PR exists to remove.
    h2 = _agent(td_norm=True, td_clip=5.0, batch_size=8)
    _fill_uniform(h2, -5000.0)
    lh2 = h2.learn()
    # The clip is exactly 5.0, so the Huber maximum is exactly 0.5*5 - 0.5
    # = 4.5. Asserting <= the bound (not <) keeps this from passing or
    # failing on a float32 ULP; clip_frac == 1.0 is the real claim, that
    # every residual in a degenerate batch was bounded.
    assert (
        math.isfinite(lh2["td"]) and lh2["td"] <= 4.5
    ), f"degenerate batch must stay clipped, got {lh2['td']}"
    assert (
        lh2["adv_clip_frac"] == 1.0
    ), f"every residual should be clipped, got {lh2['adv_clip_frac']}"

    # #416b send-back: td_clip is validated at the constructor too, not just
    # the CLI. clamp(-0, 0) would silently zero every update.
    for bad in (0.0, -1.0, -5.0):
        try:
            _agent(td_norm=True, td_clip=bad)
        except ValueError:
            pass
        else:
            raise SystemExit(f"FAIL: ctor accepted td_clip={bad}")
    assert _agent(td_norm=True, td_clip=0.5).td_clip == 0.5

    # #416b send-back: provenance travels with the weights, and a resume that
    # switches conditioning says so. Per-batch statistics are still not
    # checkpointed -- they are recomputed every learn() call by design.
    with tempfile.TemporaryDirectory() as tmp2:
        p2 = os.path.join(tmp2, "n.pt")
        a.save_weights(p2)
        blob = torch.load(p2, weights_only=True)
        assert (
            blob["td_norm"] is True and blob["td_clip"] == 5.0
        ), "conditioning must be recorded so a resume can detect a switch"
        assert "adv_scale" not in blob, "per-batch state must not be checkpointed"

        # Same conditioning: no warning.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _agent(td_norm=True, td_clip=5.0).load_weights(p2) is True
        assert (
            "td_norm=" not in buf.getvalue()
        ), f"matching provenance should be quiet: {buf.getvalue()}"

        # Switched off: the resume is legal but the weights were fit under a
        # different objective, which is exactly when a pilot draws the
        # wrong conclusion. It has to be visible in the log.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _agent(td_norm=False).load_weights(p2) is True
        assert (
            "td_norm=True" in buf.getvalue() and "td_norm=False" in buf.getvalue()
        ), f"conditioning switch must warn: {buf.getvalue()}"

        # Different clip, same norm on.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _agent(td_norm=True, td_clip=3.0).load_weights(p2) is True
        assert (
            "used td_clip=5.0" in buf.getvalue() and "uses 3.0" in buf.getvalue()
        ), f"clip change must warn: {buf.getvalue()}"

        # A pre-#416b checkpoint (no provenance keys) still loads, and says
        # it predates the switch when this run has normalization on.
        p3 = os.path.join(tmp2, "old.pt")
        old_blob = {k: v for k, v in blob.items() if k not in ("td_norm", "td_clip")}
        torch.save(old_blob, p3)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _agent(td_norm=True, td_clip=5.0).load_weights(p3) is True
        assert (
            "predates td_norm provenance" in buf.getvalue()
        ), f"pre-#416b checkpoint must announce itself: {buf.getvalue()}"
    print("TORCH_TD_NORM_OK")

    # #1144: a contextually invalid command leaves the observation alone, so
    # it earns no score and no intrinsic bonus. Without a cost on that
    # transition a greedy policy settles on it forever. The penalty is opt-in,
    # touches only the TD target, and must not alter any auxiliary head.
    p = 0.5
    discount = 0.5

    def _self_loop_agent(penalty, moving=False, curious=False, aux=False):
        torch.manual_seed(0)
        agent = TorchDQNAgent(
            replay_size=4,
            batch_size=4,
            hidden=8,
            rnd_dim=4,
            rnd_lambda=0.1 if curious else 0.0,
            noop_penalty=penalty,
            td_norm=False,
            alpha=0.1,
            gamma=discount,
        )
        state = [0.0] * OBS_SIZE
        state[0] = 1.0
        other = [0.0] * OBS_SIZE
        if not moving:
            other = list(state)
        else:
            other[1] = 1.0
        x = torch.tensor([state], dtype=torch.float32)
        with torch.no_grad():
            action = int(agent.q.get_q(x)[0].argmax())
        for _ in range(4):
            agent.store(
                {
                    "state": state,
                    "action": action,
                    "reward": 0.0,
                    "next_state": other,
                    "done": 0.0,
                    "gold": 1.0 if aux else 0.0,
                    "loot": 2.0 if aux else 0.0,
                    "market": -1.5 if aux else 0.0,
                    "quest_reward": 3.0 if aux else 0.0,
                    "quest_intrinsic": 0.0,
                    "rnd_bonus": 2.0 if aux else 0.0,
                }
            )
        return agent, x, action

    def _q(agent, x, action):
        with torch.no_grad():
            return float(agent.q.get_q(x)[0, action])

    stuck, x, action = _self_loop_agent(p)
    free, _, _ = _self_loop_agent(0.0)
    moving, xm, action_m = _self_loop_agent(p, moving=True)
    moving_free, _, _ = _self_loop_agent(0.0, moving=True)
    for _ in range(30):
        stuck.learn()
        free.learn()
        moving.learn()
        moving_free.learn()
    bound = -p / (1.0 - discount)
    q_stuck = _q(stuck, x, action)
    q_free = _q(free, x, action)
    assert bound <= q_stuck < -0.1, f"no-op Q must turn negative: {q_stuck}"
    assert q_free > 0.1, f"unpenalized control stayed positive: {q_free}"
    q_moving = _q(moving, xm, action_m)
    assert q_moving > 0.1, f"state-changing transition got penalized: {q_moving}"
    assert (
        abs(q_moving - _q(moving_free, xm, action_m)) < 1e-5
    ), "penalty must be inert when the observation changes"

    # The same two agents, seeded identically and given nonzero auxiliary
    # targets: only the TD loss may differ. One learn step so the shared
    # trunk has not carried the TD gradient into the heads yet.
    aux_on, _, _ = _self_loop_agent(p, curious=True, aux=True)
    aux_off, _, _ = _self_loop_agent(0.0, curious=True, aux=True)
    l_on = aux_on.learn()
    l_off = aux_off.learn()
    assert l_on["td"] != l_off["td"], "penalty must move the TD loss"
    for head in ("gold", "loot", "market", "quest", "rnd"):
        assert l_on[head] == l_off[head], f"{head} target changed with the penalty"

    with tempfile.TemporaryDirectory() as tmp3:
        w = os.path.join(tmp3, "noop.pt")
        stuck.save_weights(w)
        blob = torch.load(w, weights_only=True)
        assert blob["noop_penalty"] == p, "penalty must travel with the weights"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _self_loop_agent(p)[0].load_weights(w) is True
        assert "noop_penalty=" not in buf.getvalue(), buf.getvalue()

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _self_loop_agent(0.0)[0].load_weights(w) is True
        assert (
            f"noop_penalty={p}" in buf.getvalue() and "uses 0.0" in buf.getvalue()
        ), f"penalty switch must warn: {buf.getvalue()}"

        old = os.path.join(tmp3, "old-noop.pt")
        torch.save({k: v for k, v in blob.items() if k != "noop_penalty"}, old)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert _self_loop_agent(p)[0].load_weights(old) is True
        assert (
            "predates noop penalty provenance" in buf.getvalue()
        ), f"old checkpoint must announce itself: {buf.getvalue()}"

    farm_args = _Args()
    farm_args.noop_penalty = p
    assert TorchFarm(farm_args).agent.noop_penalty == p
    print("TORCH_NOOP_PENALTY_OK")

    # #1144 send-back: a reward-only penalty is swallowed by the max
    # bootstrap because a no-op's next_state is its own state. With other
    # actions holding large Q, greedy argmax just switches no-ops. The
    # bootstrap itself must be cut on no-op rows.
    def _inflated_noop_probe(penalty):
        torch.manual_seed(3)
        agent = TorchDQNAgent(
            replay_size=8,
            batch_size=8,
            hidden=8,
            rnd_dim=4,
            rnd_lambda=0.0,
            noop_penalty=penalty,
            td_norm=False,
            alpha=0.2,
            gamma=0.9,
        )
        # Flatten the trunk to zero features so Q(s, a) is exactly the head
        # bias. Set every action to a large value, then train one of them on
        # a self-loop. The isolated bias is the action the test moves.
        with torch.no_grad():
            for net in (agent.q, agent.target):
                for param in net.trunk.parameters():
                    param.zero_()
                net.q_head.weight.zero_()
                net.q_head.bias.fill_(10.0)
        state = [0.0] * OBS_SIZE
        state[0] = 1.0
        x = torch.tensor([state], dtype=torch.float32)
        with torch.no_grad():
            noop_action = int(agent.q.get_q(x)[0].argmax())
        for _ in range(8):
            agent.store(
                {
                    "state": state,
                    "action": noop_action,
                    "reward": 0.0,
                    "next_state": list(state),
                    "done": 0.0,
                    "gold": 0.0,
                    "loot": 0.0,
                    "market": 0.0,
                    "quest_reward": 0.0,
                    "quest_intrinsic": 0.0,
                    "rnd_bonus": 0.0,
                }
            )
        for _ in range(80):
            agent.learn()
        with torch.no_grad():
            q = agent.q.get_q(x)[0]
        return float(q[noop_action]), float(q.max()), int(q.argmax()), noop_action

    q_noop, q_max, argmax, noop_action = _inflated_noop_probe(1.0)
    assert q_noop < -0.5, f"no-op Q must collapse to -penalty, got {q_noop}"
    assert q_max >= 9.5, f"inflated actions must stay high, got {q_max}"
    assert argmax != noop_action, "greedy policy must leave the no-op"
    print("TORCH_NOOP_BOOTSTRAP_OK")

print("ALL_TRAINING_HEALTH_OK")
