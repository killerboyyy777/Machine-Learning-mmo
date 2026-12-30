"""Plugin system unit tests (no live server needed).

Run from the repo root:  python tests/test_plugins.py
Covers #62/#152: registry + discovery, config validation, policy arity,
slot specs, weighted conductor slots, 4-arg supervisor delivery.
"""

import asyncio
import contextlib
import inspect
import random
import io
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.conductor.conductor import Conductor
from ml.conductor.registry import Registry
from ml.conductor.supervisor import AgentTask
from ml.plugins import (
    REGISTRY,
    AgentPlugin,
    discover,
    get,
    instantiate,
    parse_slot,
    register,
)

# --- built-ins registered ---
discover()
assert {"linear", "torch", "gather", "dungeon", "market", "commissioner"} <= set(
    REGISTRY
)
print("BUILTINS_OK")

# --- config validation ---
lin = instantiate("linear")
assert lin.epsilon == 0.5 and lin.checkpoint is None
lin2 = instantiate("linear", epsilon="0.2")  # coerced str -> float
assert lin2.epsilon == 0.2
try:
    instantiate("linear", bogus=1)
    raise SystemExit("FAIL: unknown config accepted")
except ValueError:
    pass
try:
    get("nope")
    raise SystemExit("FAIL: unknown plugin accepted")
except KeyError:
    pass
print("CONFIG_OK")

# --- a configured linear checkpoint that does not load is refused (#1393) ---
with tempfile.TemporaryDirectory() as _tmp:
    _missing = os.path.join(_tmp, "missing.json")
    try:
        instantiate("linear", checkpoint=_missing)
        raise SystemExit("FAIL: linear plugin accepted a missing checkpoint")
    except ValueError as _exc:
        assert "missing.json" in str(_exc), _exc
    _corrupt = os.path.join(_tmp, "corrupt.json")
    with open(_corrupt, "w", encoding="utf-8") as _fh:
        _fh.write("not a checkpoint")
    try:
        instantiate("linear", checkpoint=_corrupt)
        raise SystemExit("FAIL: linear plugin accepted a corrupt checkpoint")
    except ValueError:
        pass
    assert lin.load(_missing) is False
print("LINEAR_CHECKPOINT_OK")

# --- policy arity: learned 3-arg, scripted 4-arg ---
assert len(inspect.signature(lin.make_policy()).parameters) == 3
gather = instantiate("gather")
assert len(inspect.signature(gather.make_policy()).parameters) == 4
print("ARITY_OK")

# --- external discovery from a plugin dir ---
with tempfile.TemporaryDirectory() as tmp:
    with open(os.path.join(tmp, "mybots.py"), "w") as f:
        f.write(
            "from ml.plugins import AgentPlugin, register\n"
            "@register\n"
            "class Ext(AgentPlugin):\n"
            "    name = 'ext'\n"
            "    agent_type = 'custom'\n"
            "    api_version = 2\n"
            "    def act(self, obs, aid, mask=None):\n"
            "        return 0\n"
        )
    before = set(REGISTRY)
    discover(tmp)
    assert "ext" in REGISTRY and set(REGISTRY) - before == {"ext"}
    assert instantiate("ext").make_policy()(None, "x") == 0
    del REGISTRY["ext"]  # keep the global registry clean for other tests
print("DISCOVERY_OK")

# --- slot spec parsing ---
assert parse_slot("gather") == {
    "plugin": "gather",
    "config": {},
    "env": {},
    "weight": 1,
}
s = parse_slot(
    "torch:checkpoint=X.pt,epsilon=0.1,env_reward_mode=econ,env_max_steps=200"
)
assert s == {
    "plugin": "torch",
    "config": {"checkpoint": "X.pt", "epsilon": 0.1},
    "env": {"reward_mode": "econ", "max_steps": 200},
    "weight": 1,
}, s
for bad in ("", ":epsilon=1", "gather:epsilon", "gather:=1"):
    try:
        parse_slot(bad)
        raise SystemExit(f"FAIL: bad slot accepted: {bad!r}")
    except ValueError:
        pass
print("SLOT_PARSE_OK")

# --- weighted slots cycle deterministically ---
with tempfile.TemporaryDirectory() as tmp:
    cond = Conductor(
        os.path.join(tmp, "c"),
        max_agents=6,
        runners=[
            {"plugin": "gather", "weight": 2},
            {"plugin": "dungeon", "weight": 1},
        ],
    )
    order = [cond._next_slot()["label"] for _ in range(6)]
    assert order == ["gather", "gather", "dungeon"] * 2, order
    # a raw runner dict still works as one slot in runners
    cond2 = Conductor(
        os.path.join(tmp, "c2"),
        max_agents=2,
        runners=[{"env_factory": lambda aid: None, "policy_fn": lambda o, a: 0}],
    )
    assert cond2._next_slot()["label"] == "custom"
    assert Conductor(os.path.join(tmp, "c3"), max_agents=2)._next_slot() is None
print("SLOTS_OK")

# --- per-type status breakdown ---
with tempfile.TemporaryDirectory() as tmp:
    reg = Registry(os.path.join(tmp, "r"), max_agents=5)
    reg.register("a1", "linear")
    reg.register("a2", "torch")
    reg.record_episode("a1", 10.0)
    reg.record_episode("a1", 20.0)
    reg.record_episode("a2", 4.0)
    cond = Conductor(os.path.join(tmp, "c"), max_agents=5)
    cond.registry = reg  # point at the hand-built registry
    by_type = cond.status()["by_type"]
    assert by_type["linear"] == {
        "alive": 1,
        "episodes": 2,
        "mean_reward": 15.0,
    }, by_type
    assert by_type["torch"] == {"alive": 1, "episodes": 1, "mean_reward": 4.0}, by_type
print("BY_TYPE_OK")


class _Env:
    def __init__(self):
        self._state = {
            "room_id": "town_square",
            "is_dungeon": False,
            "dungeon_floor": 0,
        }

    def valid_action_mask(self):
        from ml.ml_env import N_ACTIONS

        return [1] * N_ACTIONS

    async def reset(self):
        await asyncio.sleep(0)
        return {"o": 0}

    async def step(self, action):
        await asyncio.sleep(0)
        return ({"o": 1}, 0.5, True, {})


# --- supervisor passes env to 4-arg policies ---
seen = {}


async def _run_once(task):
    gen = task.run()
    async for _ev in gen:
        task.cancel()
        await gen.aclose()
        break
    return task


def _p4(obs, aid, mask, env):
    seen.update(aid=aid, mask=list(mask), env=env)
    return 0


async def _go():
    return await _run_once(AgentTask("q4", _Env(), _p4, max_steps=2))


at = asyncio.run(_go())
assert seen["aid"] == "q4" and isinstance(seen["mask"], list)
assert isinstance(seen["env"], _Env) and at.steps == 1
print("ENV_ARITY_OK")


def _bughunt_377():
    import importlib
    import json

    import server as srv
    from ml.conductor.runners import make_env_factory
    from ml.ml_env import MERCHANT_NAMES, TextMMOEnv
    from ml.plugins import _import_builtins
    from ml.plugins.scripted import (
        CommissionerPlugin,
        PartyLeaderPlugin,
        ScriptedPolicy,
    )

    factory = make_env_factory(url="ws://x:1", reward_mode="score", curriculum_stage=1)
    env = factory("BugA")
    assert env.curriculum_stage == 1
    assert env.url == "ws://x:1"
    assert make_env_factory(curriculum_auto=True)("BugB").curriculum_auto is True
    print("ENV_KWARGS_OK")

    slot = parse_slot("gather:weight=3")
    assert slot["weight"] == 3 and slot["config"] == {}, slot
    slot2 = parse_slot("torch:checkpoint=X.pt,weight=2,epsilon=0.1")
    assert slot2["weight"] == 2, slot2
    assert slot2["config"] == {"checkpoint": "X.pt", "epsilon": 0.1}, slot2
    for _bad in (
        "gather:weight=0",
        "gather:weight=-2",
        "gather:weight=many",
        "gather:weight=1.9",
        "gather:weight=0.5",
    ):
        try:
            parse_slot(_bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"weight accepted: {_bad}")
    print("SLOT_WEIGHT_OK")

    real_import = importlib.import_module

    def _boom(name):
        if name.endswith("torch_plugin"):
            raise ImportError("no torch")
        if name.endswith("scripted"):
            raise ImportError("boom-scripted")
        return real_import(name)

    importlib.import_module = _boom
    try:
        _import_builtins()
        raise SystemExit("FAIL: scripted ImportError swallowed")
    except ImportError as exc:
        assert "boom-scripted" in str(exc)
    finally:
        importlib.import_module = real_import

    def _torch_only(name):
        if name.endswith("torch_plugin"):
            raise ImportError("no torch")
        return real_import(name)

    importlib.import_module = _torch_only
    try:
        _import_builtins()
    finally:
        importlib.import_module = real_import
    print("BUILTIN_IMPORT_OK")

    arrow_env = TextMMOEnv("BugArrow")
    arrow_env._state["npc_names"] = list(MERCHANT_NAMES[:1])
    arrow_env._state["pack_units"] = 0
    arrow_env._state["pack_max"] = 24
    cmd = arrow_env._action_to_cmd("buy_arrows")
    want = srv.ITEM_DEFS["arrow"]["name"]
    assert cmd == {"cmd": "buy", "item": want}, cmd
    print("BUY_ARROWS_OK")

    pol = ScriptedPolicy()
    sig_env = TextMMOEnv("BugSig")
    sig_env._state["open_commissions"] = []
    sig0 = pol._stuck_state_sig(sig_env)
    sig_env._state["open_commissions"] = [
        {"id": 1, "poster": "O", "target": "rat", "kills": 3, "gold": 10}
    ]
    sig1 = pol._stuck_state_sig(sig_env)
    sig_env._state["open_commissions"] = [
        {"id": 1, "poster": "O", "target": "rat", "kills": 2, "gold": 10}
    ]
    sig2 = pol._stuck_state_sig(sig_env)
    assert sig0 != sig1
    assert sig1 != sig2
    print("STUCK_SIG_OK")

    with tempfile.TemporaryDirectory() as tmp:
        reg = Registry(tmp, max_agents=5)
        reg.register("b1", "linear", parent_id="p0")
        reg.save()
        with open(os.path.join(tmp, "registry.json")) as f:
            assert json.load(f)["agents"][0]["parent_id"] == "p0"
        reg.reset_state("lineage")
        assert reg.get("b1").parent_id is None
        with open(os.path.join(tmp, "registry.json")) as f:
            assert json.load(f)["agents"][0]["parent_id"] is None
    print("RESET_LINEAGE_OK")

    class _Duck:
        def __init__(self):
            self._state = {
                "hp": 20,
                "max_hp": 20,
                "open_commissions": [],
                "party_size": 1,
                "npc_names": [],
            }
            self.name = "duck"

        def valid_action_mask(self):
            from ml.ml_env import N_ACTIONS

            return [1] * N_ACTIONS

    duck = _Duck()
    mask = duck.valid_action_mask()
    list(CommissionerPlugin().plan(duck, mask))
    list(PartyLeaderPlugin().plan(duck, mask))
    assert isinstance(CommissionerPlugin().select(duck), int)
    assert isinstance(PartyLeaderPlugin().select(duck), int)
    print("DUCK_STEP_OK")


_bughunt_377()
print("BUGHUNT_377_OK")


# =====================================================================
# #68: the researcher-injected-Python half of the reward DSL. A plugin
# supplies reward(signals); the conductor carries it to the supervisor,
# which hands it to the env.
# =====================================================================


def _reward_dsl_68():
    import asyncio

    from ml.conductor.conductor import _materialize_slot
    from ml.conductor.registry import Registry
    from ml.conductor.supervisor import Supervisor
    from ml.plugins import AgentPlugin, parse_slot, register

    # --- the base default abstains, so no existing plugin changes reward ---
    assert AgentPlugin().reward({}) is None
    from ml.plugins import get

    discover()
    for name in sorted(REGISTRY):
        # Unbound, on purpose: this checks the inherited default on the
        # class, and constructing the torch plugin would need torch, which
        # the offline CI job does not install.
        assert get(name).reward(None, {"score_delta": 1.0}) is None, name
    print("REWARD_HOOK_DEFAULT_OK")

    # --- a plugin that overrides reward() ---
    _Rew_calls = []

    @register
    class _Rew(AgentPlugin):
        name = "rewtest"
        api_version = 2
        agent_type = "custom"

        def act(self, obs, agent_id, mask=None):
            return 0

        def reward(self, signals):
            _Rew_calls.append(dict(signals))
            return 0.5 * signals["xp_delta"] + 1.2 * signals["profit"]

    slot = _materialize_slot(parse_slot("rewtest"), "ws://x:1")
    assert callable(slot["reward_hook"]), slot.keys()
    assert callable(slot["learn_hook"])  # unchanged alongside it

    # raw runner slots have no plugin, so no reward hook
    raw = _materialize_slot(
        {"env_factory": lambda a: None, "policy_fn": lambda *a: 0}, "ws://x:1"
    )
    assert raw["reward_hook"] is None, raw["reward_hook"]
    print("REWARD_HOOK_SLOT_OK")

    # --- the supervisor hands the hook to the env before step 1 ---
    class _RE:
        """Duck env: reward_fn must land as a plain attribute, since a
        slot can pair any plugin with any env."""

        def __init__(self):
            self.goal = None
            self.reward_fn = None
            self.rewarded = []

        async def reset(self):
            await asyncio.sleep(0)  # yield like a real (network) env
            return {"x": 0.0}

        async def step(self, action):
            await asyncio.sleep(0)
            r = self.reward_fn({"xp_delta": 1.0, "profit": 2.0})
            self.rewarded.append(r)
            return {"x": 1.0}, r, True, {}

        def valid_action_mask(self):
            return [1]

    async def _run(tmpdir):
        env = _RE()
        reg = Registry(os.path.join(tmpdir, "sup"), max_agents=5)
        reg.register("r1", "custom")
        sup = Supervisor(reg)
        ok = await sup.start_agent(
            "r1",
            lambda aid: env,
            lambda o, a: 0,
            max_steps=1,
            reward_hook=slot["reward_hook"],
        )
        assert ok, "start_agent refused the agent"
        assert env.reward_fn is not None, "hook never reached the env"
        # the hook is stored for PBT restart, which must not lose it
        assert sup._specs["r1"][6] is not None
        await asyncio.sleep(0.2)
        await sup.stop_all()
        return env

    with tempfile.TemporaryDirectory() as tmpdir:
        env = asyncio.run(_run(tmpdir))
    assert (
        env.rewarded and abs(env.rewarded[0] - (0.5 * 1.0 + 1.2 * 2.0)) < 1e-9
    ), env.rewarded
    assert _Rew_calls, "plugin reward() was never called"
    assert "xp_delta" in _Rew_calls[0]
    del REGISTRY["rewtest"]
    print("REWARD_HOOK_SUPERVISOR_OK")

    # --- a PBT restart re-attaches the hook ---
    async def _restart(tmpdir):
        reg = Registry(os.path.join(tmpdir, "re"), max_agents=5)
        reg.register("r2", "custom")
        sup = Supervisor(reg)
        env2 = _RE()
        envs = iter([_RE(), env2])
        await sup.start_agent(
            "r2",
            lambda aid: next(envs),
            lambda o, a: 0,
            max_steps=1,
            reward_hook=slot["reward_hook"],
        )
        assert await sup.restart_agent("r2") is True
        assert env2.reward_fn is not None, "restart lost the reward hook"
        await sup._shutdown(sup._tasks["r2"])

    with tempfile.TemporaryDirectory() as tmpdir:
        asyncio.run(_restart(tmpdir))
    print("REWARD_HOOK_RESTART_OK")

    # --- slot spec carries a formula with commas intact (#68) ---
    s = parse_slot(
        "torch:env_reward_formula=clamp(0.5*xp_delta, 0, 2) - 0.1*deaths," "epsilon=0.1"
    )
    assert s["env"]["reward_formula"] == "clamp(0.5*xp_delta, 0, 2) - 0.1*deaths", s
    assert s["config"] == {"epsilon": 0.1}, s
    # and the comma split still separates plain params
    s2 = parse_slot("linear:checkpoint=a.pt,epsilon=0.2,env_max_steps=5")
    assert s2["config"] == {"checkpoint": "a.pt", "epsilon": 0.2}, s2
    assert s2["env"] == {"max_steps": 5}, s2
    # unbalanced parens are not a slot-syntax error: the text passes
    # through whole and the formula parser reports it properly, with a
    # character position
    _unb = parse_slot("torch:env_reward_formula=clamp(0.5*xp_delta, 0, 2")
    assert _unb["env"]["reward_formula"] == "clamp(0.5*xp_delta, 0, 2", _unb
    from ml.ml_env import TextMMOEnv

    try:
        TextMMOEnv("Unb", reward_formula=_unb["env"]["reward_formula"])
        raise SystemExit("FAIL: unbalanced formula accepted at construction")
    except ValueError as e:
        assert "clamp" in str(e), e
    # --- on a REAL TextMMOEnv the same assignment must reach _reward_fn
    # AND flip _has_custom_reward (#68 send-back P0). The duck _RE above
    # stores the attribute itself, so it cannot catch a hook that is dead
    # on the env the farm actually runs.
    from ml.conductor.runners import make_env_factory

    _MADE = []

    def _dead_env(aid):
        # Nothing listens here: this test only needs a real TextMMOEnv, and
        # the assertions run before any await, so no socket is opened.
        env = make_env_factory(
            url="ws://127.0.0.1:1",
            connect_timeout=0.05,
            close_timeout=0.05,
            connect_retries=0,
        )(aid)
        _MADE.append(env)
        return env

    async def _real(tmpdir):
        real = _dead_env("real-hook")
        assert real._has_custom_reward is False, "a bare env is already custom"
        reg = Registry(os.path.join(tmpdir, "rl"), max_agents=5)
        reg.register("r3", "custom")
        sup = Supervisor(reg)
        ok = await sup.start_agent(
            "r3",
            lambda aid: real,
            lambda o, a: 0,
            max_steps=1,
            reward_hook=slot["reward_hook"],
        )
        assert ok, "start_agent refused the agent"
        # No await between here and the asserts: the task body has not run.
        assert real._reward_fn is slot["reward_hook"], "hook missed the real env"
        assert (
            real._has_custom_reward is True
        ), "the real env would have paid the mode reward instead"
        sig = real._reward_signals(
            score_gain=5.0,
            xp_gain=1.0,
            levels=0,
            gold_delta=0.0,
            inv_delta=0.0,
            deaths=0,
            gold_lost=0.0,
            gold_dropped=0.0,
            xp_lost=0.0,
            steps_since_death=0,
        )
        assert sig["xp_delta"] == 1.0 and "profit" in sig, sig
        r = real._compute_reward(
            score_gain=5.0,
            xp_gain=1.0,
            levels=0,
            gold_delta=0.0,
            inv_delta=0.0,
            party_before=1,
            signals=sig,
        )
        assert abs(r - 0.5) < 1e-9, (r, "hook value was not delivered")
        assert _Rew_calls and _Rew_calls[-1]["xp_delta"] == 1.0
        assert real.custom_reward_errors == 0, real.custom_reward_errors
        await sup._shutdown(sup._tasks["r3"])
        return sup

    with tempfile.TemporaryDirectory() as tmpdir:
        asyncio.run(_real(tmpdir))

    # --- and a PBT restart re-attaches it to a real env ---
    async def _real_restart(tmpdir):
        reg = Registry(os.path.join(tmpdir, "rr"), max_agents=5)
        reg.register("r4", "custom")
        sup = Supervisor(reg)
        _MADE.clear()
        envs = iter([_dead_env("first"), _dead_env("second")])
        await sup.start_agent(
            "r4",
            lambda aid: next(envs),
            lambda o, a: 0,
            max_steps=1,
            reward_hook=slot["reward_hook"],
        )
        assert await sup.restart_agent("r4") is True
        second = _MADE[-1]
        assert (
            second._reward_fn is slot["reward_hook"]
        ), "restart lost the hook on a real env"
        assert second._has_custom_reward is True
        await sup._shutdown(sup._tasks["r4"])

    with tempfile.TemporaryDirectory() as tmpdir:
        asyncio.run(_real_restart(tmpdir))
    print("REWARD_HOOK_REAL_ENV_OK")

    # --- text-valued slot keys stay text (#68 send-back): a numeric
    # formula is degenerate, but it must not be typed into an int that
    # compile_formula rejects, which killed the agent at startup.
    _num = parse_slot(
        "linear:env_reward_formula=42,env_max_steps=7," "env_step_delay=0.25"
    )
    assert _num["env"] == {
        "reward_formula": "42",
        "max_steps": 7,
        "step_delay": 0.25,
    }, _num["env"]
    assert isinstance(_num["env"]["max_steps"], int)
    assert isinstance(_num["env"]["step_delay"], float)
    assert parse_slot("gather:env_url=1.5")["env"]["url"] == "1.5"
    # non-text keys are still coerced, so plugin config is unaffected
    _cfg = parse_slot("linear:checkpoint=a.pt,epsilon=0.2,flag=true")
    assert _cfg["config"] == {"checkpoint": "a.pt", "epsilon": 0.2, "flag": True}, _cfg[
        "config"
    ]
    TextMMOEnv("SlotNum", reward_formula=_num["env"]["reward_formula"])
    print("SLOT_TEXT_VALUES_OK")

    print("SLOT_FORMULA_COMMA_OK")


_reward_dsl_68()
print("REWARD_DSL_68_OK")


# --- v1 hooks are called: on_episode_end per episode, load on restore (#2385) ---


async def _wait_until(predicate, timeout=2.0):
    """Bound a wait on a background task instead of a fixed sleep."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


async def _v1_hooks(tmpdir):
    from ml.conductor.conductor import _plugin_policy_factory
    from ml.conductor.supervisor import Supervisor

    class _Done:
        # The sleeps let the event loop run the test body between episodes;
        # an env that never suspends would spin the episode loop forever.
        async def reset(self):
            await asyncio.sleep(0)
            return {"x": 0.0}

        async def step(self, action):
            await asyncio.sleep(0)
            return {"x": 1.0}, 1.0, True, {}

        def valid_action_mask(self):
            return [1]

    class _HookPlugin(AgentPlugin):
        name = "hooktest2385"
        api_version = 2
        agent_type = "custom"

        def __init__(self):
            super().__init__()
            self.episodes = []
            self.loaded = []

        def act(self, obs, agent_id, mask=None):
            return 0

        def on_episode_end(self, info):
            self.episodes.append(dict(info))

        def load(self, path):
            self.loaded.append(path)
            return True

    loaded = []

    @register
    class _NoCheckpointPlugin(_HookPlugin):
        name = "nocheckpoint2385"
        api_version = 2

        def load(self, path):
            loaded.append(path)
            return True

    class _CheckpointPlugin(_HookPlugin):
        name = "hookcp2385"
        api_version = 2

        def __init__(self):
            super().__init__()
            self.loaded = []

        @classmethod
        def config_schema(cls):
            return {"checkpoint": {"type": str, "default": None}}

        def load(self, path):
            self.loaded.append(path)
            return True

    checkpoint = os.path.join(tmpdir, "hooks", "weights.pt")
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    with open(checkpoint, "w", encoding="utf-8") as fh:
        fh.write("weights")

    plugin = _HookPlugin()
    reg = Registry(os.path.join(tmpdir, "episodes"), max_agents=5)
    reg.register("h1", "custom")
    sup = Supervisor(reg)
    assert await sup.start_agent(
        "h1",
        lambda aid: _Done(),
        plugin.make_policy(),
        max_steps=1,
        learn_hook=plugin.learn,
    ), "start_agent refused the agent"
    assert await _wait_until(lambda: plugin.episodes), "on_episode_end never ran"
    assert plugin.episodes[0]["agent_id"] == "h1", plugin.episodes
    assert plugin.episodes[0]["episode"] == 1, plugin.episodes
    await sup.stop_all()

    slot = _HookPlugin()
    reg2 = Registry(os.path.join(tmpdir, "restore"), max_agents=5)
    reg2.register("h2", "custom", checkpoint=checkpoint)
    sup2 = Supervisor(reg2)
    assert await sup2.start_agent(
        "h2",
        lambda aid: _Done(),
        slot.make_policy(),
        max_steps=1,
        learn_hook=slot.learn,
        # The REAL factory: it builds the plugin from its own schema, so a
        # no-checkpoint plugin must still come out constructible.
        policy_factory=_plugin_policy_factory("nocheckpoint2385", {}),
    ), "start_agent refused the restorable agent"
    assert await sup2.restart_agent("h2") is True
    assert loaded == [checkpoint], loaded
    # A plugin that declares a checkpoint key loads it in its constructor,
    # so the restore hook must not run a second time.
    doubled = _CheckpointPlugin()
    sup2._restore_plugin_checkpoint(doubled.learn, checkpoint)
    assert doubled.loaded == [], doubled.loaded

    # A failed restore keeps the policy but is not silent.
    class _BrokenLoad(_NoCheckpointPlugin):
        name = "brokenload2385"

        def load(self, path):
            raise OSError("disk")

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        sup2._restore_plugin_checkpoint(_BrokenLoad().learn, checkpoint)
    assert "plugin load failed" in err.getvalue(), err.getvalue()
    await sup2.stop_all()


with tempfile.TemporaryDirectory() as _tmpdir:
    asyncio.run(_v1_hooks(_tmpdir))
print("V1_HOOKS_OK")


def _admission_68():
    """#176: a drop-in is admitted only when its manifest holds up."""
    from ml.plugins import load_plugins

    body = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class {cls}(AgentPlugin):\n"
        "    name = '{name}'\n"
        "    agent_type = '{agent_type}'\n"
        "    api_version = 2\n"
        "    @classmethod\n"
        "    def config_schema(cls):\n"
        "        return {schema}\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    good = body.format(
        cls="GoodBot68",
        name="goodbot68",
        agent_type="custom",
        schema="{'speed': {'type': int, 'default': 3, 'help': 'pace'}}",
    )
    bad_type = body.format(
        cls="BadType68",
        name="badtype68",
        agent_type="invented",
        schema="{'speed': {'type': int, 'default': 3, 'help': 'pace'}}",
    )
    bad_schema = body.format(
        cls="BadSchema68",
        name="badschema68",
        agent_type="custom",
        schema="{'speed': 3}",
    )
    with tempfile.TemporaryDirectory() as tmp:
        for module, source in (
            ("plugin_good_68", good),
            ("plugin_bad_type_68", bad_type),
            ("plugin_bad_schema_68", bad_schema),
        ):
            with open(os.path.join(tmp, module + ".py"), "w", encoding="utf-8") as fh:
                fh.write(source)
        admitted, rejected = load_plugins(tmp)
        # Fresh process: startup imports the built-ins before it snapshots, so
        # `admitted` names the drop-in only. In this process discover() already
        # ran at import, which would hide a regression to the buggy order.
        root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        )
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {root!r})\n"
            "from ml.plugins import load_plugins\n"
            f"admitted, rejected = load_plugins({tmp!r})\n"
            "print('|'.join(admitted))\n"
        )
        fresh = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=False
        )
        assert fresh.returncode == 0, fresh.stderr
        # Importing the plugin package can print its own banner; the admitted
        # line is the last one.
        tail = fresh.stdout.strip().splitlines()[-1]
        assert tail.split("|") == ["goodbot68"], fresh.stdout
    assert "goodbot68" in admitted, admitted
    reasons = dict(rejected)
    assert "badtype68" in reasons, reasons
    assert "agent_type" in reasons["badtype68"], reasons["badtype68"]
    assert "badschema68" in reasons, reasons
    assert "config_schema" in reasons["badschema68"], reasons["badschema68"]
    # One bad file does not stop the good one in the same directory.
    assert isinstance(get("goodbot68")(), object)
    # A rejected plugin is not selectable.
    try:
        get("badtype68")
    except KeyError:
        pass
    else:
        raise AssertionError("a rejected plugin must not be selectable")
    # A container image copies ml/ but not plugins/, so absence is not an error.
    assert load_plugins(os.path.join(tmp, "does-not-exist-68")) == ([], [])
    for name in ("goodbot68", "badtype68", "badschema68"):
        REGISTRY.pop(name, None)
    print("PLUGIN_ADMISSION_OK")


def _import_probe_68():
    import ml.plugins as plugins_mod
    from ml.plugins import load_plugins

    good = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "\n"
        "@register\n"
        "class ProbeGood68(AgentPlugin):\n"
        "    name = 'probgood68'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    hang = "import time\n\ntime.sleep(30)\n"
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "plugin_probe_good_68.py"), "w") as f:
            f.write(good)
        with open(os.path.join(tmp, "plugin_probe_hang_68.py"), "w") as f:
            f.write(hang)
        saved = plugins_mod.IMPORT_PROBE_TIMEOUT_S
        plugins_mod.IMPORT_PROBE_TIMEOUT_S = 5.0
        try:
            admitted, rejected = load_plugins(tmp)
        finally:
            plugins_mod.IMPORT_PROBE_TIMEOUT_S = saved
        reasons = dict(rejected)
        assert "probgood68" in admitted, admitted
        assert "plugin_probe_hang_68" in reasons, reasons
        assert "did not import within" in reasons["plugin_probe_hang_68"], reasons
        # The hung file was imported in the child only, so this process never
        # paid for it: that is what the probe buys.
        assert "plugin_probe_hang_68" not in sys.modules
        REGISTRY.pop("probgood68", None)
    print("PLUGIN_IMPORT_PROBE_OK")


def _probe_paths_68():
    """#176 review: the probe has to import the way the real loader does."""
    from ml.plugins import load_plugins

    helper = "VALUE = 7\n"
    sibling = (
        "from helper_68 import VALUE\n"
        "\n"
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "\n"
        "@register\n"
        "class ProbeSibling68(AgentPlugin):\n"
        "    name = 'probsib68'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return VALUE - 7\n"
    )
    # dataclasses resolves annotations through sys.modules[cls.__module__], so
    # postponed annotations make the lookup mandatory: a probe that executes
    # the file without registering it first rejects a valid plugin.
    dataclass_source = (
        "from __future__ import annotations\n"
        "\n"
        "from dataclasses import dataclass\n"
        "\n"
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "\n"
        "@dataclass\n"
        "class Knobs68:\n"
        "    speed: int = 3\n"
        "\n"
        "\n"
        "@register\n"
        "class ProbeData68(AgentPlugin):\n"
        "    name = 'probdc68'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return Knobs68().speed - 3\n"
    )
    modules = ("helper_68", "plugin_probe_sibling_68", "plugin_probe_dataclass_68")
    with tempfile.TemporaryDirectory() as tmp:
        for fname, text in (
            ("helper_68.py", helper),
            ("plugin_probe_sibling_68.py", sibling),
            ("plugin_probe_dataclass_68.py", dataclass_source),
        ):
            with open(os.path.join(tmp, fname), "w", encoding="utf-8") as f:
                f.write(text)
        try:
            admitted, rejected = load_plugins(tmp)
            assert "probsib68" in admitted, (admitted, rejected)
            assert "probdc68" in admitted, (admitted, rejected)
            assert not rejected, rejected
            # The sibling import left a usable policy, not just an admitted name.
            assert get("probsib68")().act({}, "a") == 0
        finally:
            for name in ("probsib68", "probdc68"):
                REGISTRY.pop(name, None)
            for name in modules:
                sys.modules.pop(name, None)
    print("PLUGIN_PROBE_PATHS_OK")


_admission_68()
_import_probe_68()
_probe_paths_68()


def _manifest_edges_68():
    """#176 review: the manifest refuses what would only fail after admission."""
    from ml.plugins import AgentPlugin, load_plugins, manifest_problems

    def make(name, schema=None, agent_type="custom"):
        return type(
            "ManifestEdge68",
            (AgentPlugin,),
            {
                "name": name,
                "agent_type": agent_type,
                "api_version": 2,
                "config_schema": classmethod(lambda cls: dict(schema or {})),
                "act": lambda self, obs, agent_id, mask=None: 0,
            },
        )

    # str.islower()/isdigit() would have admitted both of these.
    for odd in ("caf\u00e9bot", "bot\u0663"):
        problems = manifest_problems(make(odd))
        assert any("ASCII" in p for p in problems), (odd, problems)

    # A string type only fails when a config first sets the value, so a None
    # default hides it until an agent starts.
    stringly = manifest_problems(
        make("stringly68", {"speed": {"type": "int", "default": None}})
    )
    assert any("callable 'type'" in p for p in stringly), stringly
    assert (
        manifest_problems(make("typed68", {"speed": {"type": int, "default": None}}))
        == []
    ), manifest_problems(make("typed68", {"speed": {"type": int, "default": None}}))

    source = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class Stringly68(AgentPlugin):\n"
        "    name = 'stringly68'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "    @classmethod\n"
        "    def config_schema(cls):\n"
        "        return {'speed': {'type': 'int', 'default': None}}\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        with open(
            os.path.join(tmp, "plugin_stringly_68.py"), "w", encoding="utf-8"
        ) as fh:
            fh.write(source)
        admitted, rejected = load_plugins(tmp)
        reasons = dict(rejected)
        assert "stringly68" not in admitted, admitted
        assert "callable 'type'" in reasons["stringly68"], reasons
    REGISTRY.pop("stringly68", None)
    print("PLUGIN_MANIFEST_EDGES_OK")


def _config_converters_1087():
    """A callable schema type is a converter, not an isinstance argument."""
    from ml.plugins import AgentPlugin, load_plugins, manifest_problems

    def parse_percent(value):
        return float(str(value).rstrip("%")) / 100

    class PercentPlugin1087(AgentPlugin):
        name = "percent1087"
        api_version = 2
        agent_type = "custom"

        @classmethod
        def config_schema(cls):
            return {
                "rate": {
                    "type": parse_percent,
                    "default": None,
                    "help": "percentage such as 25%",
                }
            }

        def act(self, obs, agent_id, mask=None):
            return 0

    assert manifest_problems(PercentPlugin1087) == []
    assert PercentPlugin1087().rate is None
    assert PercentPlugin1087(rate="25%").rate == 0.25
    try:
        PercentPlugin1087(rate="nope")
    except ValueError as exc:
        assert "bad config rate" in str(exc), exc
        # #2380: the README promises the schema in a wrong-type error too.
        assert "schema: ['rate']" in str(exc), exc
    else:
        raise AssertionError("a bad converter input was accepted")

    source = (
        "def parse_pct(value):\n"
        "    return float(str(value).rstrip('%')) / 100\n"
        "\n"
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class ConverterBot1087(AgentPlugin):\n"
        "    name = 'converterbot1087'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    @classmethod\n"
        "    def config_schema(cls):\n"
        "        return {'rate': {'type': parse_pct, 'default': None}}\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "converter1087.py"), "w", encoding="utf-8") as fh:
            fh.write(source)
        admitted, rejected = load_plugins(tmp)
        assert "converterbot1087" in admitted, (admitted, rejected)
        assert get("converterbot1087")(rate="25%").rate == 0.25
        REGISTRY.pop("converterbot1087", None)
        sys.modules.pop("converter1087", None)
    print("CONFIG_CONVERTERS_OK")


def _nonfinite_config_is_refused():
    """#1983: nan/inf never reach a numeric knob, and a bool stays a bool."""
    linear = get("linear")
    for text in ("nan", "inf", "-inf", '"nan"'):
        value = parse_slot(f"linear:epsilon={text}")["config"]["epsilon"]
        try:
            linear(epsilon=value)
        except ValueError as exc:
            assert "finite" in str(exc), exc
        else:
            raise AssertionError(f"accepted non-finite epsilon {value!r}")

    class Knobs(AgentPlugin):
        name = "knobs"
        api_version = 2

        @classmethod
        def config_schema(cls):
            return {
                "count": {"type": int, "default": 1},
                "flag": {"type": bool, "default": False},
            }

    for value, wants_finite in (
        (float("inf"), True),
        (float("nan"), True),
        ("inf", False),
    ):
        try:
            Knobs(count=value)
        except ValueError as exc:
            if wants_finite:
                assert "finite" in str(exc), exc
        else:
            raise AssertionError(f"accepted non-finite count {value!r}")
    # A quoted string keeps its text, but a bool knob still reads it.
    assert Knobs(flag="false").flag is False
    assert Knobs(flag="true").flag is True
    print("NONFINITE_CONFIG_OK")


def _slot_escapes_177():
    """Dashboard config values may contain the slot grammar's delimiters."""
    encoded = r"linear:msg=hello\, world,eq=a\=b,path=C:\\tmp\\new"
    slot = parse_slot(encoded)
    assert slot["config"] == {
        "msg": "hello, world",
        "eq": "a=b",
        "path": "C:\\tmp\\new",
    }, slot
    # Unescaped delimiters keep their old meaning: commas inside parentheses
    # belong to the formula, and a plain comma still starts a new param.
    formula = parse_slot("linear:env_reward_formula=clamp(0, 1),epsilon=0.2")
    assert formula["env"]["reward_formula"] == "clamp(0, 1)", formula
    assert formula["config"]["epsilon"] == 0.2, formula
    print("SLOT_ESCAPES_OK")


def _slot_quoted_delimiters_2043():
    """A quoted value's parens and commas are text, not slot syntax (#2043)."""
    slot = parse_slot('probe:k="a(b",n=2')
    assert slot["config"] == {"k": "a(b", "n": 2}, slot
    slot = parse_slot('probe:msg="x,y",n=2')
    assert slot["config"] == {"msg": "x,y", "n": 2}, slot
    # A quoted formula is a string, not a formula: no paren tracking inside.
    slot = parse_slot('probe:f="clamp(0, 1",n=2')
    assert slot["config"] == {"f": "clamp(0, 1", "n": 2}, slot
    # The dashboard encoder doubles backslashes before the JSON literal, so
    # a value containing a quote arrives as \\" and must not flip parity.
    slot = parse_slot(r'probe:k="a\\"b",n=2')
    assert slot["config"] == {"k": 'a"b', "n": 2}, slot
    # A hand-written slot-level \" is one escaped quote too.
    slot = parse_slot(r'probe:k="a\"b",n=2')
    assert slot["config"] == {"k": 'a"b', "n": 2}, slot
    # json.dumps escapes non-ASCII and control characters; the escape covers
    # one character, so the literal still closes after it.
    slot = parse_slot(r'probe:k="caf\\u00e9",n=2')
    assert slot["config"] == {"k": "caf\u00e9", "n": 2}, slot
    slot = parse_slot(r'probe:k="a\\nb",n=2')
    assert slot["config"] == {"k": "a\nb", "n": 2}, slot
    print("SLOT_QUOTED_OK")


_slot_escapes_177()
_slot_quoted_delimiters_2043()
_nonfinite_config_is_refused()
_manifest_edges_68()
_config_converters_1087()


def _api_version_1487():
    """The plugin API is pinned at v2 and admission enforces it (#1487, #2363)."""
    from ml.plugins import (
        PLUGIN_API_VERSION,
        AgentPlugin,
        check_api_version,
        load_plugins,
        manifest_problems,
    )

    assert PLUGIN_API_VERSION == 2
    assert AgentPlugin.api_version == PLUGIN_API_VERSION
    discover()
    for name in sorted(REGISTRY):
        assert REGISTRY[name].api_version == PLUGIN_API_VERSION, name
        try:
            instantiate(name)  # every shipped plugin builds against v2
        except ImportError:
            # Torch stays a lazy import; only its plugin may need an extra
            # dependency to build, and the offline job does not install it.
            assert name == "torch", (name, "only torch may need an extra dep")

    class FuturePlugin1487(AgentPlugin):
        name = "future1487"
        agent_type = "custom"
        api_version = PLUGIN_API_VERSION + 1

        def act(self, obs, agent_id, mask=None):
            return 0

    problems = manifest_problems(FuturePlugin1487)
    assert any("api_version" in p and "v2" in p for p in problems), problems

    class InheritedPlugin1487(AgentPlugin):
        name = "inherited1487"
        agent_type = "custom"

        def act(self, obs, agent_id, mask=None):
            return 0

    # Only a version declared on the class itself counts in 2.0.
    assert "api_version" not in InheritedPlugin1487.__dict__
    assert any("api_version" in p for p in manifest_problems(InheritedPlugin1487))

    for bad in (None, True, 1.5, "1", 0, -1, PLUGIN_API_VERSION + 1):
        BadVersion1487 = type(
            "BadVersion1487",
            (AgentPlugin,),
            {"name": "bad_version_1487", "api_version": bad},
        )
        try:
            check_api_version(BadVersion1487)
        except ValueError:
            pass
        else:
            raise AssertionError(f"plugin api_version {bad!r} accepted")

    # Admission refuses a v3 drop-in through load_plugins, not just the helper.
    source = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class Future1487(AgentPlugin):\n"
        "    name = 'future1487'\n"
        "    agent_type = 'custom'\n"
        "    api_version = 3\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "future1487.py"), "w", encoding="utf-8") as fh:
            fh.write(source)
        admitted, rejected = load_plugins(tmp)
        reasons = dict(rejected)
        assert "future1487" not in admitted, admitted
        assert "api_version" in reasons["future1487"], reasons
    REGISTRY.pop("future1487", None)
    print("PLUGIN_API_VERSION_GATE_OK")


def _dropin_namespace_and_duplicates():
    """#1703/#1705: every drop-in is admitted or rejected, never silently lost."""
    from ml.plugins import load_plugins

    body = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class {cls}(AgentPlugin):\n"
        "    name = '{name}'\n"
        "    agent_type = 'custom'\n"
        "    api_version = 2\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        # A file named after an already-imported module must still load.
        with open(os.path.join(tmp, "json.py"), "w", encoding="utf-8") as fh:
            fh.write(body.format(cls="ShadowJson", name="shadow_json"))
        admitted, rejected = load_plugins(tmp)
        assert "shadow_json" in admitted, (admitted, rejected)
        assert instantiate("shadow_json").act(None, "x") == 0

    with tempfile.TemporaryDirectory() as tmp:
        # A duplicate registration is a rejection, not the end of the run.
        with open(os.path.join(tmp, "mine.py"), "w", encoding="utf-8") as fh:
            fh.write(body.format(cls="DupMine", name="linear"))
        with open(os.path.join(tmp, "partial.py"), "w", encoding="utf-8") as fh:
            fh.write(body.format(cls="PartialNew", name="partial_new"))
            fh.write(body.format(cls="PartialDup", name="linear"))
        with open(os.path.join(tmp, "good.py"), "w", encoding="utf-8") as fh:
            fh.write(body.format(cls="GoodNext", name="good_next"))
        admitted, rejected = load_plugins(tmp)
        assert "good_next" in admitted, (admitted, rejected)
        reasons = dict(rejected)
        assert "duplicate plugin name" in reasons["mine"], reasons
        assert "duplicate plugin name" in reasons["partial"], reasons
        assert "partial_new" not in REGISTRY, "a failed import must roll back"
        assert REGISTRY["linear"].__name__ != "DupMine", REGISTRY["linear"]

    with tempfile.TemporaryDirectory() as tmp:
        # A sibling that registers is executed once, whether imported by the
        # loader or by another drop-in (#1703 review).
        with open(os.path.join(tmp, "helper.py"), "w", encoding="utf-8") as fh:
            fh.write(body.format(cls="Helper", name="sibling_helper"))
        with open(os.path.join(tmp, "main.py"), "w", encoding="utf-8") as fh:
            fh.write("import helper\n" + body.format(cls="Main", name="sibling_main"))
        admitted, rejected = load_plugins(tmp)
        assert sorted(admitted) == ["sibling_helper", "sibling_main"], (
            admitted,
            rejected,
        )

    with tempfile.TemporaryDirectory() as tmp:
        # discover() imports a package entry and stays idempotent (#1705 review).
        os.makedirs(os.path.join(tmp, "pkgbot"))
        with open(
            os.path.join(tmp, "pkgbot", "__init__.py"), "w", encoding="utf-8"
        ) as fh:
            fh.write(body.format(cls="PkgBot", name="pkg_bot"))
        discover(tmp)
        assert "pkg_bot" in REGISTRY, sorted(REGISTRY)
        discover(tmp)  # a second pass must not re-register or raise
    for name in (
        "shadow_json",
        "good_next",
        "sibling_helper",
        "sibling_main",
        "pkg_bot",
    ):
        REGISTRY.pop(name, None)
    print("PLUGIN_DROPIN_NAMESPACE_OK")


_api_version_1487()


def _api_version_inherited_2355():
    """#2355/#2363: a subclass cannot inherit any api_version."""
    from ml.plugins import (
        PLUGIN_API_VERSION,
        AgentPlugin,
        check_api_version,
        manifest_problems,
    )

    class FutureParent2355(AgentPlugin):
        name = "future_parent_2355"
        agent_type = "custom"
        api_version = PLUGIN_API_VERSION + 1

    class FutureChild2355(FutureParent2355):
        name = "future_child_2355"

    assert "api_version" not in FutureChild2355.__dict__
    try:
        check_api_version(FutureChild2355)
    except ValueError as exc:
        assert "api_version" in str(exc), exc
    else:
        raise AssertionError("inherited future api_version admitted")
    assert any("api_version" in p for p in manifest_problems(FutureChild2355))

    # #2363: even a parent with the supported version cannot supply the child's.
    class CurrentParent2355(AgentPlugin):
        name = "current_parent_2355"
        agent_type = "custom"
        api_version = PLUGIN_API_VERSION

    class CurrentChild2355(CurrentParent2355):
        name = "current_child_2355"

    assert "api_version" not in CurrentChild2355.__dict__
    try:
        check_api_version(CurrentChild2355)
    except ValueError as exc:
        assert "api_version" in str(exc), exc
    else:
        raise AssertionError("inherited supported api_version admitted")
    assert any("api_version" in p for p in manifest_problems(CurrentChild2355))

    class FloatParent2355(AgentPlugin):
        name = "float_parent_2355"
        agent_type = "custom"
        api_version = float(PLUGIN_API_VERSION)

    class FloatChild2355(FloatParent2355):
        name = "float_child_2355"

    try:
        check_api_version(FloatChild2355)
    except ValueError:
        pass
    else:
        raise AssertionError("inherited float api_version admitted")
    print("PLUGIN_API_VERSION_INHERITED_OK")


_api_version_inherited_2355()


def _exit_at_import_2415():
    """#2415: exiting at import rejects that drop-in, not the whole run."""
    from ml.plugins import load_plugins

    good = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class ExitGood2415(AgentPlugin):\n"
        "    name = 'exitgood2415'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    partial = (
        "import sys\n"
        "sys.stdout.write('no trailing newline')\n"
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class Partial2415(AgentPlugin):\n"
        "    name = 'partial2415'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        for fname, text in (
            ("good_2415.py", good),
            ("partial_2415.py", partial),
            ("exit0_2415.py", "raise SystemExit(0)\n"),
            ("osexit0_2415.py", "import os\n\nos._exit(0)\n"),
        ):
            with open(os.path.join(tmp, fname), "w", encoding="utf-8") as fh:
                fh.write(text)
        try:
            admitted, rejected = load_plugins(tmp)
        except SystemExit as exc:
            raise AssertionError(f"drop-in exited the conductor: {exc!r}") from None
        reasons = dict(rejected)
        assert "exitgood2415" in admitted, (admitted, rejected)
        # A print without a newline must not hide the probe's marker.
        assert "partial2415" in admitted, (admitted, rejected)
        for name in ("exit0_2415", "osexit0_2415"):
            assert name in reasons, (name, reasons)
            assert "PROBE_OK" in reasons[name], reasons[name]
        REGISTRY.pop("exitgood2415", None)
        REGISTRY.pop("partial2415", None)
    print("PLUGIN_EXIT_AT_IMPORT_OK")


_exit_at_import_2415()


def _blocking_admission_2416():
    """#2416: blocking schema, init or second import is a bounded rejection."""
    import ml.plugins as plugins_mod
    from ml.plugins import load_plugins

    good = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class BlockGood2416(AgentPlugin):\n"
        "    name = 'blockgood2416'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    head = (
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class {cls}(AgentPlugin):\n"
        "    name = '{name}'\n"
        "    agent_type = 'custom'\n"
        "    api_version = 2\n"
    )
    schema = head.format(cls="BlockSchema2416", name="blockschema2416") + (
        "\n"
        "    @classmethod\n"
        "    def config_schema(cls):\n"
        "        import time\n"
        "\n"
        "        time.sleep(1)\n"
        "        return {}\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    schema_exit = head.format(cls="SchemaExit2416", name="schemaexit2416") + (
        "\n"
        "    @classmethod\n"
        "    def config_schema(cls):\n"
        "        raise SystemExit(0)\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    init = head.format(cls="BlockInit2416", name="blockinit2416") + (
        "\n"
        "    def __init__(self, **config):\n"
        "        import time\n"
        "\n"
        "        time.sleep(1)\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    second = (
        "import os\n"
        "import time\n"
        "\n"
        "_marker = os.path.join(os.path.dirname(__file__), 'second_2416.marker')\n"
        "if os.path.exists(_marker):\n"
        "    time.sleep(1)\n"
        "else:\n"
        "    open(_marker, 'w').close()\n"
        "\n"
        "from ml.plugins import AgentPlugin, register\n"
        "\n"
        "@register\n"
        "class SecondImport2416(AgentPlugin):\n"
        "    name = 'secondimport2416'\n"
        "    api_version = 2\n"
        "    agent_type = 'custom'\n"
        "\n"
        "    def act(self, obs, agent_id, mask=None):\n"
        "        return 0\n"
    )
    saved = getattr(plugins_mod, "ADMISSION_TIMEOUT_S", None)
    plugins_mod.ADMISSION_TIMEOUT_S = 0.5
    try:
        for fname, text, key in (
            ("block_schema_2416.py", schema, "blockschema2416"),
            ("schema_exit_2416.py", schema_exit, "schemaexit2416"),
            ("block_init_2416.py", init, "blockinit2416"),
            ("second_hang_2416.py", second, "second_hang_2416"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                with open(
                    os.path.join(tmp, "good_2416.py"), "w", encoding="utf-8"
                ) as fh:
                    fh.write(good)
                with open(os.path.join(tmp, fname), "w", encoding="utf-8") as fh:
                    fh.write(text)
                try:
                    admitted, rejected = load_plugins(tmp)
                except SystemExit as exc:
                    raise AssertionError(
                        f"{fname} exited the conductor: {exc!r}"
                    ) from None
                reasons = dict(rejected)
                assert "blockgood2416" in admitted, (fname, admitted, rejected)
                assert key in reasons, (fname, reasons)
                if key != "schemaexit2416":
                    assert "did not finish within" in reasons[key], (
                        fname,
                        reasons[key],
                    )
                REGISTRY.pop("blockgood2416", None)
        # Let every abandoned worker wake up: a rejected import must not
        # publish itself after the fact.
        time.sleep(1.5)
        for name in ("blockschema2416", "blockinit2416", "secondimport2416"):
            assert name not in REGISTRY, name
        assert not any(
            key.startswith("_ml_dropin_") and "second_hang_2416" in key
            for key in sys.modules
        ), sorted(k for k in sys.modules if "second_hang_2416" in k)
    finally:
        if saved is None:
            del plugins_mod.ADMISSION_TIMEOUT_S
        else:
            plugins_mod.ADMISSION_TIMEOUT_S = saved
    print("PLUGIN_ADMISSION_TIMEOUT_OK")


_blocking_admission_2416()
_dropin_namespace_and_duplicates()


def _scripted_rng_isolated():
    """#2539: scripted roles use per-agent streams derived from the run seed."""
    from ml.ml_env import ACTIONS
    from ml.plugins.scripted import GatherPlugin

    class _ScriptEnv:
        def __init__(self, name):
            self.name = name
            self._state = {"room_id": "town_square", "hp": 20, "max_hp": 20}
            self._step_count = 0

        def valid_action_mask(self):
            return [a.startswith("move_") for a in ACTIONS]

    def env_for(name):
        return _ScriptEnv(name)

    a, b = env_for("RoleA"), env_for("RoleB")
    p1 = GatherPlugin(seed=4242)
    seq_a, seq_b = [], []
    for i in range(16):
        random.seed(1000 + i)
        seq_a.append(p1._random_move(a))
        random.seed(2000 + i)
        seq_b.append(p1._random_move(b))
    p2 = GatherPlugin(seed=4242)
    rev_b, rev_a = [], []
    for _ in range(16):
        rev_b.append(p2._random_move(b))
        rev_a.append(p2._random_move(a))
    assert seq_a == rev_a and seq_b == rev_b, (seq_a, rev_a, seq_b, rev_b)
    # Distinct agents on one shared slot get distinct streams.
    assert seq_a != seq_b, (seq_a, seq_b)
    # Conductor passes the run seed into scripted slots.
    with tempfile.TemporaryDirectory() as td:
        c = Conductor(
            td,
            seed=4242,
            resume=False,
            runners=[{"plugin": "gather"}, {"plugin": "linear"}],
        )
        assert c._slots[0]["learn_hook"].__self__.seed == 4242
    print("SCRIPTED_RNG_ISOLATED_OK")


_scripted_rng_isolated()
print("ALL_PLUGINS_OK")
