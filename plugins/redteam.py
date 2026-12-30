"""Red-team exploit hunter drop-in plugin (#624).

Watches reward signals for value beyond honest play (an abnormal gold or
profit delta) and emits bounded, serializable findings. Each finding carries
a compact repro of the recent transitions, in the same row shape the Phase 1
transcript writer uses, so a researcher can replay it without this server.

This is a drop-in for the v0.16 plugin runtime: ``--slot redteam:...`` loads
it like any other plugin, no conductor change. It observes and reports; it
abstains from the reward (returns None) and places no orders, so it cannot
change the world it is auditing.

Set ``out_dir`` in the slot config (e.g. ``--slot redteam:out_dir=/tmp/findings``)
to persist each finding as its own JSON file. Findings stay in the in-memory
buffer as well, so callers that can reach the plugin still get them; disk is
the path that survives process exit. Without ``out_dir`` nothing is written.

Note: the slot shares one plugin instance across all its agents. A finding's
agent_id is therefore best-effort (the last agent that acted); the
authoritative per-agent repro is the transcript produced by the runtime,
which ml.repro.compact_repro folds by agent_id and incarnation.
"""

import os
import random

from ml.plugins import PLUGIN_API_VERSION, AgentPlugin, register
from ml.repro import SCHEMA_VERSION, _finite, compact_repro, write_repro


@register
class RedTeam(AgentPlugin):
    """Explore a world and report suspicious reward signals."""

    name = "redteam"
    agent_type = "custom"
    api_version = PLUGIN_API_VERSION

    @classmethod
    def config_schema(cls):
        return {
            "epsilon": {
                "type": float,
                "default": 0.25,
                "help": "chance to pick a random valid action",
            },
            "gold_spike": {
                "type": float,
                "default": 50.0,
                "help": "gold_delta at or above this is a finding",
            },
            "profit_spike": {
                "type": float,
                "default": 40.0,
                "help": "profit at or above this is a finding",
            },
            "buffer": {
                "type": int,
                "default": 8,
                "help": "recent transitions kept for a repro",
            },
            "max_findings": {
                "type": int,
                "default": 20,
                "help": "bounded finding buffer",
            },
            "seed": {
                "type": int,
                "default": 0,
                "help": "exploration RNG seed (reproducible)",
            },
            "out_dir": {
                "type": str,
                "default": "",
                "help": "directory to persist finding repros (empty = memory only)",
            },
        }

    def __init__(self, **config):
        super().__init__(**config)
        self._limit = max(1, int(self.buffer if self.buffer is not None else 8))
        self._max_findings = max(
            1, int(self.max_findings if self.max_findings is not None else 20)
        )
        self._gold_spike = _finite(self.gold_spike)
        if self._gold_spike is None:
            self._gold_spike = 50.0
        self._profit_spike = _finite(self.profit_spike)
        if self._profit_spike is None:
            self._profit_spike = 40.0
        self._rng = random.Random(int(self.seed or 0))
        self._out_dir = str(self.out_dir or "").strip() or None
        self._buffer = []
        self._findings = []
        self._pending = None
        self._finding_counter = 0
        self._agent_id = None
        self._episode = 1
        self._step = 0

    def act(self, obs, agent_id, mask=None):
        """Pick a valid action, exploring at random with probability epsilon."""
        self._agent_id = agent_id
        valid = [i for i, allowed in enumerate(mask) if allowed] if mask else [0]
        if not valid:
            return 0
        if self._rng.random() < float(self.epsilon or 0.0):
            return valid[self._rng.randrange(len(valid))]
        return valid[0]

    def reward(self, signals):
        """Flag abnormal value, but never change the env's reward."""
        if not isinstance(signals, dict):
            return None
        kind = None
        value = None
        gold = _finite(signals.get("gold_delta"))
        profit = _finite(signals.get("profit"))
        if gold is not None and gold >= self._gold_spike:
            kind, value = "gold_spike", gold
        elif profit is not None and profit >= self._profit_spike:
            kind, value = "profit_spike", profit
        if kind is None:
            return None
        finding = {
            "schema_version": SCHEMA_VERSION,
            "defect_class": kind,
            "agent_id": self._agent_id,
            "episode": self._episode,
            "value": value,
            "trigger": {
                key: signals.get(key)
                for key in ("gold_delta", "profit", "score_delta", "deaths")
            },
        }
        if len(self._findings) < self._max_findings:
            self._findings.append(finding)
        # The transition whose reward triggered this finding reaches learn()
        # after this hook, so the repro is attached there (#2130).
        self._pending = finding
        return None

    def _finish_pending(self):
        """Attach a pending finding's repro and persist it."""
        finding = self._pending
        if finding is None:
            return
        self._pending = None
        finding["repro"] = compact_repro(
            list(self._buffer), defect_class=finding["defect_class"]
        )
        if self._out_dir is not None:
            self._persist(finding)

    def _persist(self, finding):
        """Write one finding under a unique name; never overwrite a file.

        The name is ``<defect_class>-<fingerprint>-<counter>.json``. The
        per-instance counter separates identical trajectories, and the
        existence check skips names a previous run already used, so a fresh
        instance pointed at the same out_dir cannot overwrite old evidence.
        A disk failure is swallowed: persistence must never change the run
        this plugin is only auditing.
        """
        defect = (
            "".join(
                c
                for c in str(finding.get("defect_class") or "finding")
                if c.isalnum() or c in "-_"
            )
            or "finding"
        )
        repro = finding.get("repro")
        fingerprint = repro.get("fingerprint") if isinstance(repro, dict) else None
        fingerprint = (
            "".join(c for c in str(fingerprint or "nofp") if c.isalnum() or c in "-_")
            or "nofp"
        )
        base = f"{defect}-{fingerprint}"
        path = None
        for _ in range(100000):
            name = f"{base}-{self._finding_counter}.json"
            self._finding_counter += 1
            candidate = os.path.join(self._out_dir, name)
            if not os.path.exists(candidate):
                path = candidate
                break
        if path is None:
            return
        destination = os.path.abspath(path)
        finding["path"] = destination
        try:
            write_repro(finding, destination)
        except OSError:
            # No file, no path: the finding must not claim evidence that a
            # later reader cannot open (#2131).
            finding.pop("path", None)

    def learn(self, prev_obs, action, reward, next_obs, done):
        """Keep a bounded transition buffer for the next finding's repro."""
        self._buffer.append(
            {
                "agent_id": self._agent_id,
                "episode": self._episode,
                "step": self._step,
                "prev_obs": prev_obs,
                "action": action,
                "reward": reward,
                "obs": next_obs,
                "done": bool(done),
            }
        )
        if len(self._buffer) > self._limit:
            self._buffer.pop(0)
        self._step += 1
        if done:
            self._episode += 1
            self._step = 0
        self._finish_pending()
        return None

    def findings(self):
        """A copy of the bounded finding buffer."""
        return [dict(item) for item in self._findings]

    def drain_findings(self):
        """Return and clear the finding buffer."""
        out = self.findings()
        self._findings.clear()
        return out
