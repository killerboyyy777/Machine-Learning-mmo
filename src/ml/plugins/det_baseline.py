"""Deterministic non-learning baseline plugin (#2261).

A fixed heuristic over the env's observation and valid-action mask, with no
training, no RNG and no wall-clock reads. It is a comparison arm and reward
probe, never a calibration source for the v1.0 balance gate.

Decision boundary: ``select(env)`` reads ``env._state``,
``env.valid_action_mask()``, ``env._step_count`` and the live world tables
(``srv.npcs``, ``srv.ROOMS``, ``srv.gather_nodes``), matching the scripted
baseline plugins. Every tie-break is by a sorted room or direction name or by
the fixed ACTIONS order. The only state the plugin keeps is a deterministic
patrol cursor per character that advances when it reaches its target and
resets on episode restart. No RNG, wall clock or learned weights enter the
decision path. The world still supplies nondeterminism (server RNG for spawns
and loot, tick timing, other players and the live market book), so identical
observations, world state and cursor always produce identical actions.
Byte-for-byte reproducibility is proved offline on fixed streams; two live
runs on the same seeds are comparable, not byte identical at the world level.
"""

import sys
from collections import deque

try:
    from ..root_paths import asset_root
except ImportError:  # flat import as the plugins package
    from root_paths import asset_root

ROOT = asset_root()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from ..ml_env import ACTIONS, BANK_KEEP_PURSE, pack_full
except ImportError:
    from ml_env import ACTIONS, BANK_KEEP_PURSE, pack_full

import server as srv  # noqa: E402

from . import PLUGIN_API_VERSION, AgentPlugin, register  # noqa: E402

ACTION_INDEX = {name: index for index, name in enumerate(ACTIONS)}


@register
class DetBaselinePlugin(AgentPlugin):
    """Fixed priority loop: recover, fight, gather, bank, move.

    The env mask enforces legality (winnable attacks, affordable heals, bank
    room and purse thresholds), so this policy only orders candidates and
    resolves ties deterministically.
    """

    name = "det_baseline"
    agent_type = "scripted"
    api_version = PLUGIN_API_VERSION

    BANK_ROOMS = frozenset(("town_square", "market"))
    HEAL_ROOM = "healing_spring"
    MARKET_ROOM = "market"
    LOW_HP_FRAC = 0.35
    HURT_FRAC = 0.6

    def __init__(self, **config):
        super().__init__(**config)
        self._patrol = {}

    def _first(self, mask, names):
        for name in names:
            index = ACTION_INDEX.get(name)
            if index is not None and mask[index]:
                return index
        return None

    def _incoming(self, room):
        return sum(
            max(0, int(npc.get("attack") or 0))
            for npc in (getattr(srv, "npcs", {}) or {}).values()
            if npc.get("room") == room and npc.get("hostile")
        )

    def _survivable(self, env, room):
        hp = max(1, int(env._state.get("hp") or 1))
        incoming = self._incoming(room)
        return incoming <= 0 or incoming < hp

    def _exits(self, room):
        return sorted((srv.ROOMS.get(room, {}) or {}).get("exits", {}).items())

    def _path(self, env, start, target, safe=True):
        """Shortest exit path with sorted tie-breaks, skipping lethal rooms."""
        if start == target or start not in srv.ROOMS or target not in srv.ROOMS:
            return None
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            room, path = queue.popleft()
            for direction, dest in self._exits(room):
                if dest in seen or dest not in srv.ROOMS:
                    continue
                if dest != target and self._incoming(dest) > 0:
                    if safe or not self._survivable(env, dest):
                        continue
                next_path = path + [direction]
                if dest == target:
                    return next_path
                seen.add(dest)
                queue.append((dest, next_path))
        return None

    def _move_along(self, env, target, mask, safe=True):
        path = self._path(env, env._state.get("room_id"), target, safe=safe)
        if not path:
            return None
        return self._first(mask, ("move_" + path[0],))

    def _escape(self, env, mask):
        """Valid move into the calmest reachable room, in ACTIONS order."""
        options = []
        for direction, dest in self._exits(env._state.get("room_id")):
            index = ACTION_INDEX.get("move_" + direction)
            if index is not None and mask[index]:
                options.append((self._incoming(dest), index))
        if not options:
            return None
        least = min(incoming for incoming, _ in options)
        return min(index for incoming, index in options if incoming == least)

    def _bank_action(self, state, mask):
        in_bank = state.get("room_id") in self.BANK_ROOMS
        if not in_bank:
            return None
        return self._first(mask, ("bank_deposit", "bank_withdraw"))

    def _gather_candidates(self, env):
        """Reachable calm rooms with gather nodes, in fixed room-name order."""
        nodes = getattr(srv, "gather_nodes", {}) or {}
        rooms = {
            node.get("room")
            for node in nodes.values()
            if node.get("room") in srv.ROOMS and self._incoming(node["room"]) == 0
        }
        start = env._state.get("room_id")
        return [
            room
            for room in sorted(rooms)
            if room == start or self._path(env, start, room) is not None
        ]

    def _patrol_target(self, env, cands):
        """Next calm gather room in a fixed cyclic patrol, without RNG."""
        key = getattr(env, "name", None) or "unnamed"
        step = int(getattr(env, "_step_count", 0) or 0)
        st = self._patrol.get(key)
        if st is None or step < st["step"] or st["rooms"] != cands:
            st = {"step": step, "rooms": cands, "index": 0}
            self._patrol[key] = st
        st["step"] = step
        if cands[st["index"]] == env._state.get("room_id"):
            st["index"] = (st["index"] + 1) % len(cands)
        return cands[st["index"]]

    def _target(self, env, mask):
        s = env._state
        room = s.get("room_id")
        hp = int(s.get("hp", 1) or 1)
        max_hp = max(1, int(s.get("max_hp", 1) or 1))
        gold = int(s.get("gold", 0) or 0)

        if not s.get("equipped"):
            move = self._move_along(env, self.MARKET_ROOM, mask)
            if move is not None:
                return move
        if hp / max_hp < self.HURT_FRAC:
            move = self._move_along(env, self.HEAL_ROOM, mask)
            if move is not None:
                return move
        if gold > BANK_KEEP_PURSE and room not in self.BANK_ROOMS:
            banks = sorted(
                self.BANK_ROOMS,
                key=lambda r: (len(self._path(env, room, r) or [10**6]), r),
            )
            for bank in banks:
                move = self._move_along(env, bank, mask)
                if move is not None:
                    return move
        if (pack_full(s) or len(s.get("inv_names") or []) >= 4) and gold < 40:
            move = self._move_along(env, self.MARKET_ROOM, mask)
            if move is not None:
                return move
        cands = self._gather_candidates(env)
        if cands:
            move = self._move_along(env, self._patrol_target(env, cands), mask)
            if move is not None:
                return move
        return None

    def select(self, env):
        mask = env.valid_action_mask()
        s = env._state
        room = s.get("room_id")
        hp = int(s.get("hp", 1) or 1)
        max_hp = max(1, int(s.get("max_hp", 1) or 1))
        hurt = hp < max_hp
        hostile = self._incoming(room) > 0
        attack = self._first(mask, ("attack",))

        if hurt:
            recover = self._first(mask, ("heal", "use", "rest"))
            if recover is not None:
                return recover
            if hostile and (attack is None or hp / max_hp < self.LOW_HP_FRAC):
                flee = self._first(mask, ("flee",))
                if flee is not None:
                    return flee
                escape = self._escape(env, mask)
                if escape is not None:
                    return escape

        if attack is not None and (not hurt or hp / max_hp >= self.LOW_HP_FRAC):
            return attack
        if not s.get("equipped"):
            gear = self._first(mask, ("equip", "buy"))
            if gear is not None:
                return gear
        loot = self._first(mask, ("take", "gather"))
        if loot is not None:
            return loot
        bank = self._bank_action(s, mask)
        if bank is not None:
            return bank
        sell = self._first(mask, ("sell",))
        if sell is not None and (
            pack_full(s)
            or s.get("inv_names")
            or int(s.get("gold", 0) or 0) < BANK_KEEP_PURSE
        ):
            return sell
        gear = self._first(mask, ("equip",))
        if gear is not None:
            return gear

        move = self._target(env, mask)
        if move is not None:
            return move
        move = self._escape(env, mask)
        if move is not None:
            return move
        return self._first(mask, ("look", "rest"))
