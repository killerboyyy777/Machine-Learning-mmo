# Drop-in agents

Put a `*.py` file in this folder and the conductor can run it as an agent. There is nothing else to wire. The training entry point scans this directory on startup (`--plugin-dir`). In a source checkout it defaults to here; an installed wheel has no writable copy of this folder, so it defaults to `plugins/` under the data directory (`TEXTMMO_DATA_DIR` or the working directory). It imports every file, and admits the plugins whose manifest is sound.

[Engine overview: Agents](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Engine-Overview#agents) explains where plugins fit, and the [plugin Reference](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Reference-Plugins) documents each export.

## The contract

A plugin is a subclass of `AgentPlugin` that is registered and declares a name, a family, and a config schema.

```python
from ml.plugins import AgentPlugin, register


@register
class Hello(AgentPlugin):
    name = "hello"          # selectable with --slot hello
    agent_type = "custom"   # linear, scripted, torch or custom
    api_version = 1         # the plugin API version (PLUGIN_API_VERSION)

    @classmethod
    def config_schema(cls):
        return {"speed": {"type": int, "default": 3,
                          "help": "how hard to try"}}

    def act(self, obs, agent_id, mask=None):
        return 0            # any action index the mask allows
```

`--slot hello:speed=5` then runs it. Config keys become constructor arguments, so `__init__` is inherited and validated. An unknown key or a value of the wrong type is refused with the schema in the message.

Optional hooks are all no-ops by default. The supervisor calls `on_episode_end(event)` once per completed episode with the same event it logs (`agent_id`, `episode`, `reward`, `steps`, and `vector` when the env reports one); a hook that raises is ignored. `reward(signals)` and `learn(prev_obs, action, reward, next_obs, done, next_mask=None)` run per step, and the supervisor passes `next_mask` only when the hook accepts six positional arguments. `save(path)` runs when PBT saves a checkpoint. When a slot restarts from a checkpoint, `load(path)` runs on the rebuilt plugin only if it declares no `checkpoint` config key; a plugin that declares one loads the file in its constructor instead. A plugin that overrides `select(env)` instead of `act` gets a policy built from it. `goal_dim` is reserved for goal-conditioned policies: it declares the goal-vector width a policy would consume, but nothing reads it yet, so a plugin that sets it receives no goal vector (`None` means it ignores goals).

## What admission checks

On startup each file is imported once in a child process first. The survivors are imported in the conductor and checked. A plugin that fails is dropped from the registry with its reason printed, without stopping the others:

- The name is a non-empty string of lowercase letters, digits, `-`, or `_`, and is not the reserved `base`. Duplicates are refused at import time.
- `agent_type` is one of `linear`, `scripted`, `torch`, or `custom`. Per-type status and PBT read that label, so an invented family lands in a bucket nothing else shares.
- `api_version` is the plugin API version this build implements (`PLUGIN_API_VERSION`, currently 1). A newer major is refused with a message naming the supported version, including one a subclass inherits from a non-base parent. A plugin that declares no version is admitted as v1 with a warning; that grace is removed in 2.0.0.
- `config_schema()` returns a dict of `{name: {"type": ...}}` entries.
- The plugin can be built from its own defaults.

The v1 plugin surface is the members of `AgentPlugin` documented here: `config_schema`, `act` or `select`, the reserved `goal_dim`, and the optional `on_episode_end`, `reward`, `learn`, `save` and `load` hooks. Changing one of their signatures or return contracts is a v2 change.

A file that crashes or hangs on import is caught by the child probe and named as rejected. The probe must finish the import and print its completion marker, so a drop-in that exits the interpreter at import is rejected too. The real import, `config_schema()` and default construction after the probe are bounded, so a plugin that blocks in one of them is rejected instead of hanging admission. A broken drop-in costs its own slot, not the whole run.

## What this does not do yet

Plugins run in the conductor's process. There is no sandbox. A policy exception or timeout ends that agent's episode and records a death. The conductor can replace the agent, but three consecutive policy faults from the same plugin policy retire that slot. A successfully completed episode resets its fault count. Other slots continue running.

`--policy-timeout` defaults to 5 seconds per step. With a positive timeout, the policy runs on a dedicated daemon worker thread, so a hung call costs its agent the episode instead of blocking the event loop. A timed-out call abandons its worker because Python cannot interrupt it; the call keeps running until the process exits, but the daemon worker is never joined at interpreter shutdown, so it cannot hold the conductor process open. Each plugin policy closure has its own single-worker executor, shared by the agents using that slot, so a wedged plugin does not occupy another slot's worker.

Setting `--policy-timeout 0` restores the pre-#176 inline behavior, where policy code runs on the event-loop thread. A blocking or infinite policy can then stall the whole conductor, not just its own agent. Do not use zero with untrusted or potentially blocking plugins.

Every plugin instance gets its own single worker thread, and agents that share an instance, meaning the agents of one `--slot`, share that worker. The conductor never enters `act`, `learn` or a plugin `reward` hook from two threads at once for the same plugin: with a positive `--policy-timeout` all three run on that worker, and the reward hook's wait inside `env.step()` is bounded by the same timeout. A stateful policy needs no lock. A plugin that wedges blocks only itself and cannot occupy the threads a healthy plugin behind a different slot needs. A policy that raises `TimeoutError` itself is reported as its own crash, not as a budget expiry.

The import probe runs in a child process, but a plugin's policy does not. The first `act` still happens in the conductor's process, so a policy that fails only on a real observation gets no rehearsal. Running a policy against a fixture in a child, and isolating a plugin process for the whole run, remain open work under #176.
