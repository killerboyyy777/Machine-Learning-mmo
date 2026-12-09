# Use plugins

End result: a custom agent plugin registered and running inside a soak.

## What it assumes

- A server running on `ws://localhost:8765`. See [Run the game server](server.md).
- The server dependencies installed.

## Steps

1. Write `plugins/hello.py`:

   ```python
   from ml.plugins import AgentPlugin, register


   @register
   class Hello(AgentPlugin):
       name = "hello"
       agent_type = "custom"

       @classmethod
       def config_schema(cls):
           return {"speed": {"type": int, "default": 3, "help": "how hard to try"}}

       def act(self, obs, agent_id, mask=None):
           return 0
   ```

2. Run it as a slot:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --slot hello
   ```

3. Pass config values after a colon:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --slot hello:speed=5
   ```

4. Point at another directory with `--plugin-dir`.

## The complete result

```bash
# after step 1 creates plugins/hello.py
python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --slot hello:speed=5
```

## What next

- [`plugins/README.md`](../../plugins/README.md) is the full plugin contract, including the optional hooks.
- [Agents](../../README.md#agents) explains where plugins fit.
- [The plugin Reference](../reference/plugins.md) documents each export.
