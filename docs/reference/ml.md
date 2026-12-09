# ML helpers

The remaining ML exports: the linear agent, reward formulas, checkpoint provenance, run records, transcripts, replay, telemetry, and structured logs.

```python
import ml
```

## LinearQAgent

```python
class LinearQAgent:
```

A linear Q learner: `Q(s, a) = weights[a] . features(s) + bias[a]`, trained online.

- `q_values(features)` returns one value per action.
- `act(features, epsilon, mask=None)` is epsilon-greedy over valid actions only.
- `update(features, action, reward, next_features, done, mask=None)` runs one learning step.
- `save(path)` and `load(path)` persist the weights. A checkpoint with the wrong input size is refused, not reshaped.

[Agents](../../README.md#agents)

## RewardFormula

```python
class RewardFormula:
```

A parsed formula, ready to evaluate once per step. Build one with [`compile_formula`](#compile_formula), and call `evaluate(signals)` for one step's reward.

[Actions and observations](../../README.md#actions-and-observations)

## RewardFormulaError

```python
class RewardFormulaError(ValueError):
```

A formula that cannot be parsed, or that names something unknown. The message suggests the closest real signal.

[Actions and observations](../../README.md#actions-and-observations)

## StructuredLog

```python
class StructuredLog:
```

Appends one JSON object per `log(action, ids=None, error=None, **fields)` call. A write failure never propagates.

[Observability](../../README.md#observability)

## Telemetry

```python
class Telemetry:
```

Collects raw timing samples and emits a shareable aggregate report.

- `record(metric, value_ms, agent_id=None, episode=None, step=None)` adds one sample.
- `write_jsonl()` writes the raw samples.
- `flush()` writes what is buffered.
- `write_report(path)` writes the aggregate report.

[Observability](../../README.md#observability)

## TranscriptWriter

```python
class TranscriptWriter:
```

Appends one JSON line per step to a transcript file with `record(**fields)`. It never raises, because a full disk must not kill a healthy episode. The incarnation field separates PBT generations that reuse one file.

[Observability](../../README.md#observability)

## Run

```python
class Run:
```

One training invocation, used as a context manager so a crash still closes the record. `record(**metrics)` appends a sample and folds it into the manifest, `note(**fields)` sets manifest fields, and `finish(status="finished", **extra)` closes the run. `run_id` and `samples_path` name it.

[Observability](../../README.md#observability)

## checkpoint_version

```python
def checkpoint_version(obs_size, n_actions, root=None):
```

Returns the provenance dict embedded in every checkpoint: git SHA, config hash, world hash, observation and action dimensions, and a timestamp. It never raises; an unavailable value becomes `unknown` or `missing`.

[Checkpoints](../../README.md#checkpoints)

## compile_formula

```python
def compile_formula(text):
```

Parses `text` into a [`RewardFormula`](#rewardformula) and raises [`RewardFormulaError`](#rewardformulaerror) on a bad formula.

[Actions and observations](../../README.md#actions-and-observations)

## evaluate

```python
def evaluate(formula, signals):
```

Evaluates a formula string or a compiled `RewardFormula` against one signal dict.

[Actions and observations](../../README.md#actions-and-observations)

## list_runs

```python
def list_runs(root=None):
```

Returns every run in the index, newest first. A directory without a readable manifest is skipped.

[Observability](../../README.md#observability)

## load_transcript

```python
def load_transcript(path, agent_id=None, episode=None, incarnation=None):
```

Reads a transcript file into an ordered list of step dicts, optionally filtered to one agent, episode, or incarnation.

[Observability](../../README.md#observability)

## play

```python
def play(steps, realtime=True, sleep=time.sleep, on_step=None):
```

Yields steps in order, waiting the recorded wall clock between them when `realtime` is true. `on_step` sees each step as it plays.

[Observability](../../README.md#observability)

## read_run

```python
def read_run(root, run_id):
```

Reads one run record from the index.

[Observability](../../README.md#observability)

## reference

```python
def reference():
```

Returns the signal and function vocabulary for reward formulas, for CLI help and error messages.

[Actions and observations](../../README.md#actions-and-observations)

## replay_artifact

```python
def replay_artifact(steps, source=None):
```

Builds a JSON-serializable artifact that identifies one playback by fingerprint, source, and step count.

[Observability](../../README.md#observability)

## start_run

```python
def start_run(kind, root=None, label="", seed=None, hparams=None, session_id=None, **fields):
```

Opens a run record. `kind` names the trainer, such as `torch_farm`, `dqn`, or `soak`, and the record lands in the runs index the dashboard reads.

[Observability](../../README.md#observability)
