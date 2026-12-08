"""
A PyTorch-based Deep Q-Network (DQN) agent for the text MMO.
Trains on the same observation/action space as ml_env.py, using the
server's score as the reward signal (inherits the anti-grind variety/
diminishing-returns curve for free).

Key design:
  - Observation: same flattened vector as flatten_obs() in ml_env.py,
    including the quest blocks (guard 7-dim, delver 3-dim, remedy/tonic
    6-dim, plus arrows/buff/gear features)
  - Action space: same N_ACTIONS as in ml_env.py (includes market, all
    four quest chains' accept/turn_in, and crafting actions)
  - Reward: change in server score between steps (covers kills, room
    discovery, dungeon clears, crafting, market trades, quest turn-ins,
    assist payouts)
  - Quest model: all four repeatable quests are first-class --
    guard_charm and delver (Town Guard) plus remedy and tonic (Sister
    Maren), each accepted/turned in by its giver for fixed XP + gold +
    score. The agent tracks each quest's stage from the observation,
    predicts imminent quest reward with its quest head, and gets a small
    intrinsic bonus the first time each stage transition fires per cycle
    (accept/progress) to bootstrap the long chains.
  - Auxiliary heads: predict immediate gold gain, loot value, market P&L,
    and quest score from the observation, providing self-supervised
    representation learning. The loot target is quest-aware: charm-craft
    steps regress toward the charm's gold-terms net (turn-in gold minus
    mat merchant value -- negative, teaching the sell-mats-vs-quest
    profitability tradeoff) instead of the naive inventory proxy.
  - Market tracking: monitors posted/buy/cancel orders and computes
    trading profit/loss signals for auxiliary shaping, with exact
    after-tax accounting (commercial half-up, minimum TAX_MINIMUM, never
    the whole price)
  - Architecture: 3-layer MLP with shared trunk + 5 output heads
    (Q-values, gold, loot, market-value, quest-value)
  - Training: experience replay; online TD update per step with
    auxiliary losses
  - Exploration: epsilon-greedy with linear decay, plus RND curiosity
    (frozen random target vs trained predictor; normalized prediction error
    rides the TD target with weight rnd_lambda, predictor trains separately).
    That is the exploration signal: RND pays for unfamiliar states, and
    spawn_room/spawn_spread moves the character somewhere unfamiliar to
    start with. Do not add a second novelty payment on top (#417).
  - Save/load weights: src/torch_agents/ml_weights.json (torch.save format,
    separate from the JSON weights used by ml_client.py); torch_farm.py
    defaults to ml_farm_weights.json / ml_farm_best.json instead. Note:
    obs/action growth (quest blocks, new actions) changes OBS_SIZE/N_ACTIONS,
    so older checkpoints need retraining (load warns instead of crashing on
    shape mismatch).
"""

import asyncio
import copy
import math
import random
import sys
from pathlib import Path

# Allow running as `python src/torch_agents/dqn_agent.py` from the repo root
# without extra PYTHONPATH setup: the Gym-style env lives in the sibling ml/
# folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from root_paths import asset_root  # noqa: E402

import torch
from ml_env import (
    ACTIONS,
    CONNECTION_ERRORS,
    N_ACTIONS,
    OBS_SIZE,
    QUEST_DELVER_REWARD_POINTS,
    QUEST_REWARD_POINTS,
    QUESTS,
    TextMMOEnv,
    attribute_market_pnl,
    flatten_obs,
    quest_charm_cost,
    quest_charm_net,
    reset_with_retry,
)
from gcrl import (
    GOAL_DIM,
    GROUP_AXES,
    add_vectors,
    build_episode_index,
    checkpoint_refusal,
    flows_vector,
    goal_vector,
    her_candidates,
    her_relabel,
    her_segment,
    policy_input_size,
    sample_goal,
    sample_her_candidate,
    sparse_reward,
)
from runlog import seed_everything, start_run
from torch import nn, optim
from versioning import checkpoint_version, version_notes

_REPO_ROOT = asset_root()


def _fmt_loss(v) -> str:
    """Format a loss component that is None while the replay buffer warms up."""
    return f"{v:.3f}" if v is not None else "warmup"


def _round_or_none(v):
    """Loss components are None until the buffer warms up; a float is rounded
    for the run log so the JSONL stays small and diffable (#65)."""
    return None if v is None else round(float(v), 6)


def _noop_mask(states, next_states, dones):
    """Penalty weight for unchanged, non-terminal transitions.

    A terminal row has no future to penalize, so it is excluded (#1151).
    """
    same = torch.all(states == next_states, dim=1).float()
    return same * (1.0 - dones)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class RNDNet(nn.Module):
    """Small MLP embedding observations into a k-dim curiosity space."""

    def __init__(self, obs_size: int, hidden: int = 128, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class DQN(nn.Module):
    """MLP with shared trunk + 5 output heads:

    - Q-head: N_ACTIONS Q-values (for RL)
    - Gold-head: 1 value (predict immediate gold gain)
    - Loot-head: 1 value (predict total loot value dropped)
    - Market-head: 1 value (predict immediate market P&L from buy/post/cancel)
    - Quest-head: 1 value (predict immediate quest score from a turn-in)

    All heads share the first two linear layers, then branch out. The quest
    head learns *what the quest is worth*: it regresses toward
    QUEST_REWARD_POINTS on turn-in steps and 0 otherwise, so the shared
    trunk must represent quest stage (active/ready/mats/giver) to minimize
    its error -- that representation then serves the Q-head for free.
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.q_head = nn.Linear(hidden, n_actions)
        self.gold_head = nn.Linear(hidden, 1)  # predicted gold this step
        self.loot_head = nn.Linear(hidden, 1)  # predicted loot value this step
        self.market_head = nn.Linear(hidden, 1)  # predicted market P&L this step
        self.quest_head = nn.Linear(hidden, 1)  # predicted quest score this step

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.trunk(x)
        return {
            "q": self.q_head(features),
            "gold": self.gold_head(features).squeeze(-1),
            "loot": self.loot_head(features).squeeze(-1),
            "market": self.market_head(features).squeeze(-1),
            "quest": self.quest_head(features).squeeze(-1),
        }

    def get_q(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)["q"]


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class TorchDQNAgent:
    """DQN agent with auxiliary gold/loot/market/quest prediction heads.

    The agent learns the main RL task (maximize score via the server's
    anti-grind reward signal) while simultaneously predicting the
    immediate gold, loot, market P&L, and quest score from observations.
    The auxiliary losses shape a richer state representation for free.

    Key additions for market trading:
      - Market head predicts immediate P&L from market actions
      - Agent tracks posted/buy/cancel order counts in the observation,
        plus the live tax terms and its own listings' after-tax net
      - P&L targets use the exact server tax formula (via market_net):
        buys cost full price, filled listings net price minus tax
      - Auxiliary market loss shapes the agent toward profitable trading
      - Market reward signal is added to the main score reward with
        a small weighting so it guides without overwhelming the anti-grind curve

    Key additions for quests (Town Guard repeatable quest):
      - Quest head predicts imminent quest score (QUEST_REWARD_POINTS on a
        turn-in step, 0 otherwise), forcing the trunk to encode quest stage
      - Observation carries quest_active / quest_ready / quest_has_charm /
        3 mat flags / quest_giver_here; see ml_env.QUESTS for the symbolic
        quest definition (giver, inputs, fixed repeatable reward)
      - Turn-ins already pay score via the server, so the main TD target
        learns quest value directly; the quest head is auxiliary shaping
    """

    def __init__(
        self,
        name: str = "TorchBot",
        url: str = "ws://localhost:8765",
        hidden: int = 128,
        alpha: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 50000,
        replay_size: int = 10000,
        batch_size: int = 32,
        aux_lambda: float = 0.3,  # weight for aux losses vs TD loss
        market_lambda: float = 0.1,  # weight for market auxiliary vs TD
        quest_lambda: float = 0.3,  # weight for quest auxiliary vs TD
        # Exploration bonuses must stay subordinate to server score, or the
        # policy learns to farm quest transitions instead of playing the game.
        intrinsic_lambda: float = 0.1,  # weight for quest exploration bonus
        intrinsic_accept: float = 0.1,  # bonus on quest accept (per cycle)
        intrinsic_progress: float = 0.2,  # bonus on charm craft / delver ready
        rnd_lambda: float = 0.1,  # RND curiosity start weight (0 disables)
        rnd_lambda_min: float = 0.1,  # RND curiosity floor after decay
        rnd_decay_steps: int = 100000,  # linear start->floor horizon (t_step)
        rnd_hidden: int = 128,  # RND embedding width
        rnd_dim: int = 32,  # RND embedding size
        rnd_lr: float = 1e-3,  # RND predictor learning rate
        rnd_ema: float = 0.01,  # running-stat momentum for bonus norm
        # #416b normalizes the TD residual; that changes the Bellman objective,
        # so keep it opt-in until an ablation shows it wins end-of-run score.
        td_norm: bool = False,  # per-batch advantage normalization (#416b)
        td_clip: float = 5.0,  # clip bound on the normalized advantage
        # A transition that leaves the observation unchanged pays nothing on
        # its own. Without a cost the greedy policy settles on a no-progress
        # command and stops learning (#1144). Zero keeps the old objective.
        noop_penalty: float = 0.0,
        spawn_room: str | None = None,  # walk here after login (#417)
        her: bool = False,  # goal-conditioned Q + hindsight replay (#39)
        her_social: bool = False,  # add social goals; needs a real party
        goal=None,  # explicit goal dict; paired eval shares one per seed
        device: str | None = None,  # override the cuda-if-available default
    ):
        self.name = name
        self.url = url
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.her = bool(her)
        self.her_axes = GROUP_AXES if her_social else None
        self.policy_input_size = policy_input_size(self.her)
        self.goal = (
            goal_vector(goal if goal else sample_goal(axes=self.her_axes))
            if self.her
            else []
        )
        self.q = DQN(self.policy_input_size, N_ACTIONS, hidden=hidden).to(self.device)
        self.target = DQN(self.policy_input_size, N_ACTIONS, hidden=hidden).to(
            self.device
        )
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.q.parameters(), lr=alpha)

        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.replay_size = replay_size
        self.batch_size = batch_size
        self.aux_lambda = aux_lambda
        self.market_lambda = market_lambda
        self.quest_lambda = quest_lambda
        # Quest-gated exploration bonus (step 1): small intrinsic reward on
        # first-time stage transitions per quest cycle (accept, charm craft /
        # delver ready). The quest state machine enforces progression, so the
        # bonus can't be farmed without doing the work; turn-ins already pay
        # real score, so they get no bonus. Keeps the long craft/delve chains
        # discoverable under epsilon-greedy without overwhelming the score.
        self.intrinsic_lambda = intrinsic_lambda
        self.intrinsic_accept = intrinsic_accept
        self.intrinsic_progress = intrinsic_progress

        # RND curiosity (Random Network Distillation): a frozen random
        # target net plus a predictor trained on visited states. Prediction
        # error is high in rarely-seen areas (dungeons, crafting chains)
        # and decays as they become familiar -- a pure exploration bonus
        # that complements the quest-gated bonus above. Normalized by a
        # running error std so the scale stays stable through training.
        for name, value in (
            ("rnd_lambda", rnd_lambda),
            ("rnd_lambda_min", rnd_lambda_min),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        self.rnd_lambda = rnd_lambda
        self.rnd_lambda_min = rnd_lambda_min
        self.rnd_decay_steps = rnd_decay_steps
        self.rnd_ema = rnd_ema
        self.rnd_target = RNDNet(OBS_SIZE, hidden=rnd_hidden, out_dim=rnd_dim).to(
            self.device
        )
        self.rnd_target.eval()
        for p in self.rnd_target.parameters():
            p.requires_grad_(False)
        self.rnd_pred = RNDNet(OBS_SIZE, hidden=rnd_hidden, out_dim=rnd_dim).to(
            self.device
        )
        self.rnd_opt = optim.Adam(self.rnd_pred.parameters(), lr=rnd_lr)
        self._rnd_mean = 0.0
        self._rnd_var = 1.0

        # #416b: per-batch advantage normalization + clipping. The pilot
        # showed a 14:1 death:kill ratio at level 1, so raw TD residuals
        # are one-sided and unbounded -- a handful of death transitions
        # dominate every minibatch and the gradient scale drifts with
        # episode length. Normalizing the residual conditions the update
        # magnitude without touching the value scale or the game.
        # A non-positive clip is rejected here rather than at the CLI alone:
        # this is the only guard between a bad argument and a silently
        # disabled bound (clamp(x, -0, 0) zeroes every update).
        if not math.isfinite(td_clip) or td_clip <= 0:
            raise ValueError(f"td_clip must be finite and > 0, got {td_clip!r}")
        self.td_norm = td_norm
        self.td_clip = float(td_clip)
        self.noop_penalty = float(noop_penalty)

        self.replay: list = [None] * replay_size
        self.replay_idx = 0

        self.t_step = 0
        self.episode_count = 0
        # Installed by the distributed farm. The zero flag marks a step with
        # no gradient, so the collective still runs with zero buffers.
        self.gradient_sync = None
        # Set by the CLI so a directly-constructed agent (tests) opens no run
        # directory; the run log is opt-in from the command line (#65).
        self.run = None
        self.learn_step = 0
        self.best_score: float = -float("inf")
        self.ckpt_version = None  # version dict of the loaded checkpoint

        self.spawn_room = spawn_room
        self.last_reset_error = None  # names the failure when a reset wedges

        # Tracking per-episode for auxiliary supervision
        self._prev_gold: float = 0.0
        self._prev_inventory_ids: set[str] | None = None

        # Market tracking state
        self._bought_items: int = 0
        # Own standing sell orders from the last step (env info) plus gold
        # received since the last snapshot: a vanished order is a sale only
        # when that gold covers its after-tax net (#1421).
        self._prev_own_orders: list = []
        self._market_pending_gold: float = 0.0

    def _epsilon(self) -> float:
        progress = min(1.0, self.t_step / max(1, self.epsilon_decay_steps))
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    def set_goal(self, goal=None) -> None:
        """Adopt a goal from env info; a missing goal keeps this episode's."""
        if self.her and goal:
            self.goal = goal_vector(goal)

    def policy_features(self, features: list[float]) -> list[float]:
        return list(features) + list(self.goal) if self.her else list(features)

    def act(
        self,
        features: list[float],
        epsilon: float | None = None,
        mask: list[int] | None = None,
    ) -> int:
        if epsilon is None:
            epsilon = self._epsilon()
        valid = [a for a in range(N_ACTIONS) if mask is None or mask[a]]
        if not valid:
            valid = list(range(N_ACTIONS))
        if random.random() < epsilon:
            return random.choice(valid)
        with torch.no_grad():
            x = torch.tensor(
                [self.policy_features(features)],
                dtype=torch.float32,
                device=self.device,
            )
            q_vals = self.q.get_q(x).squeeze(0)
            best = max(valid, key=lambda a: float(q_vals[a].item()))
        return int(best)

    def _rnd_weight(self) -> float:
        """Effective curiosity weight: linear start->floor over
        rnd_decay_steps by t_step (mirrors _epsilon). Zero start disables."""
        if self.rnd_lambda <= 0:
            return 0.0
        progress = min(1.0, self.t_step / max(1, self.rnd_decay_steps))
        return self.rnd_lambda + (self.rnd_lambda_min - self.rnd_lambda) * progress

    def _rnd_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-row mean-squared prediction error (no grad)."""
        with torch.no_grad():
            target = self.rnd_target(x)
        pred = self.rnd_pred(x)
        return ((pred - target) ** 2).mean(dim=1)

    def rnd_bonus(self, features: list[float]) -> float:
        """Normalized curiosity bonus for one observation. Updates the
        running error stats online, so repeated states pay less."""
        x = torch.tensor([features], dtype=torch.float32, device=self.device)
        raw = float(self._rnd_error(x).item())
        self._rnd_mean += self.rnd_ema * (raw - self._rnd_mean)
        self._rnd_var += self.rnd_ema * ((raw - self._rnd_mean) ** 2 - self._rnd_var)
        std = max(1e-4, self._rnd_var**0.5)
        return max(0.0, (raw - self._rnd_mean) / std)

    def update_rnd(self, states: torch.Tensor) -> float:
        """One predictor step toward the frozen target on a batch of
        states. Returns the mean predictor loss."""
        self.rnd_pred.train()
        self.rnd_opt.zero_grad()
        with torch.no_grad():
            target = self.rnd_target(states)
        loss = nn.functional.mse_loss(self.rnd_pred(states), target)
        loss.backward()
        self.rnd_opt.step()
        return float(loss.detach())

    def store(self, transition: dict) -> None:
        self.replay[self.replay_idx] = transition
        self.replay_idx = (self.replay_idx + 1) % self.replay_size

    def sync_gradients(self) -> None:
        """Apply the reduced update for a step with no local learn."""
        if self.gradient_sync is not None:
            self.gradient_sync(self.q, zero=True)
            self.optimizer.step()

    def learn(self) -> dict[str, float | None]:
        """One learning step: sample a minibatch from replay and perform
        a TD update with auxiliary gold/loot/market/quest prediction heads.

        TD target uses shaped reward r = r_score + lambda_i * r_intrinsic
        + lambda_r * r_rnd - noop_penalty * (state == next_state), where
        r_intrinsic is the quest-gated exploration bonus stored per
        transition. Turn-in points are NOT a separate TD term: they arrive
        inside r_score (score-delta), so adding them again double-counts quest
        chains (#378); quest_reward supervises the aux quest head only.
        Checkpoints saved before #378 learned Q with score+quest and read
        biased high -- retrain, or expect downward drift as the new target
        takes over.
        Loss = L_TD + alpha * (L_gold + L_loot) + beta * L_market
        + gamma_q * L_quest, with alpha/beta/gamma_q = aux/market/quest lambdas.
        Returns a dict of loss components for logging."""
        # Buffer warm-up keys on a fillable minibatch (#222), not the full
        # 10k buffer: gating on replay_size meant default --steps runs
        # performed zero gradient steps while looking like training.
        available = [i for i, t in enumerate(self.replay) if t is not None]
        if len(available) < self.batch_size:
            self.sync_gradients()
            return {
                "td": None,
                "gold": None,
                "loot": None,
                "market": None,
                "quest": None,
                "rnd": None,
                "adv_scale": None,
                "adv_clip_frac": None,
            }
        indices = random.sample(available, self.batch_size)
        batch = [self.replay[i] for i in indices if self.replay[i] is not None]

        # HER is additive: the sampled transitions stay in the batch, and a
        # failed transition gains copies of the suffix that reaches a goal it
        # observed later. Relabelling only the earlier transition leaves the
        # step that satisfied the goal without a hindsight success reward.
        if self.her:
            relabeled = []
            seen = set()
            index = build_episode_index(self.replay)
            for t in batch:
                if t.get("done") or float(t.get("reward", 0.0)) != 0.0:
                    continue
                if not t.get("next_achieved"):
                    continue
                future = sample_her_candidate(her_candidates(batch, t))
                if future is None:
                    continue
                achieved = list(future["next_achieved"])
                for original in her_segment(self.replay, t, achieved, index=index):
                    marker = (id(original), tuple(float(v) for v in achieved))
                    if marker in seen:
                        continue
                    seen.add(marker)
                    relabeled.append(her_relabel(original, achieved))
            batch = batch + relabeled

        if len(batch) < self.batch_size:
            self.sync_gradients()
            return {
                "td": None,
                "gold": None,
                "loot": None,
                "market": None,
                "quest": None,
                "rnd": None,
                "adv_scale": None,
                "adv_clip_frac": None,
            }

        states = torch.tensor(
            [
                (
                    list(b["state"]) + list(b.get("goal", self.goal))
                    if self.her
                    else b["state"]
                )
                for b in batch
            ],
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.tensor(
            [b["action"] for b in batch], dtype=torch.int64, device=self.device
        )
        rewards = torch.tensor(
            [b["reward"] for b in batch], dtype=torch.float32, device=self.device
        )
        next_states = torch.tensor(
            [
                (
                    list(b["next_state"]) + list(b.get("goal", self.goal))
                    if self.her
                    else b["next_state"]
                )
                for b in batch
            ],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.tensor(
            [b["done"] for b in batch], dtype=torch.float32, device=self.device
        )
        noop = _noop_mask(states, next_states, dones)
        next_masks = torch.tensor(
            [b.get("next_mask", [1] * N_ACTIONS) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )

        gold_targets = torch.tensor(
            [b.get("gold_delta", 0.0) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )
        loot_targets = torch.tensor(
            [b.get("loot_delta", 0.0) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )
        market_targets = torch.tensor(
            [b.get("market_pnl", 0.0) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )
        quest_targets = torch.tensor(
            [b.get("quest_reward", 0.0) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )
        intrinsic_targets = torch.tensor(
            [b.get("quest_intrinsic", 0.0) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )
        rnd_targets = torch.tensor(
            [b.get("rnd_bonus", 0.0) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )

        # (forward() returns a dict of heads; Q-values live under "q")
        q_vals = self.q.get_q(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # r = score + quest-intrinsic + RND curiosity (the exploration
        # bonuses ride the TD target; the predictor itself trains below).
        # Turn-in points already live inside `rewards` (score-delta), so
        # quest_targets must NOT ride the TD target too (#378); they
        # supervise the aux quest head only.
        shaped = (
            rewards
            + self.intrinsic_lambda * intrinsic_targets
            + self._rnd_weight() * rnd_targets
            - self.noop_penalty * noop
        )
        with torch.no_grad():
            next_q = self.target.get_q(next_states)
            valid = next_masks > 0.5
            # act() cannot execute masked actions in the next state, so they
            # must not supply the bootstrap value either (#991). A row with
            # no valid action has no reachable future: bootstrap zero.
            masked_q = next_q.masked_fill(~valid, -float("inf"))
            target_q = torch.where(
                valid.any(dim=1),
                masked_q.max(dim=1).values,
                torch.zeros_like(next_q[:, 0]),
            )
            # A no-op keeps next_states equal to states, so the max bootstrap
            # feeds V(s) back into the no-op's own target and swallows the
            # penalty. Only cut the bootstrap when a penalty is set.
            cut = noop * float(self.noop_penalty > 0.0)
            td_targets = shaped + self.gamma * target_q * (1.0 - dones) * (1.0 - cut)

        # #416b: fit q toward its own value plus a per-batch normalized,
        # clipped advantage. Normalizing the residual (not the target)
        # keeps the Bellman backup and the absolute value scale intact,
        # which a centered target would destroy: centering td_targets
        # would make every state's target zero-mean and unlearnable.
        adv_raw = td_targets - q_vals.detach()
        # #416b NaN guard. std() defaults to the unbiased estimator, which
        # divides by n-1: a batch of one returns NaN, and that NaN would
        # reach the loss and then the weights, so a single short minibatch
        # silently ends the run. The population std is the right
        # denominator for a batch statistic regardless.
        adv_std = (
            float(adv_raw.std(unbiased=False).item()) if adv_raw.numel() >= 2 else 0.0
        )
        # Degeneracy is judged relative to the residual level, not against
        # an absolute epsilon. A batch of mathematically identical rows
        # still carries float32 rounding spread, and that spread scales
        # with the magnitude: a -5000 residual lands at std ~5e-4, which
        # an absolute 1e-8 threshold would sail straight past, leaving the
        # division by ~0 in place. Comparing the spread to the level
        # catches true degeneracy at any reward scale while still
        # standardizing any batch with real variation.
        adv_level = abs(float(adv_raw.mean().item())) + 1.0
        if self.td_norm and adv_std > 1e-6 * adv_level:
            adv_scale = adv_std
            adv = (adv_raw - adv_raw.mean()) / (adv_std + 1e-6)
            clipped = adv.clamp(-self.td_clip, self.td_clip)
            clip_frac = float(((clipped - adv).abs() > 0).float().mean().item())
            adv = clipped
        elif self.td_norm:
            # Degenerate batch: fewer than two samples, or every residual
            # identical (std ~ 0, e.g. an all-zero reward stretch). Centering
            # then divides by ~0 and would zero out the common-mode signal,
            # which is real information. Keep the raw residual, still
            # clipped, so the direction is learned and stays bounded.
            adv = adv_raw.clamp(-self.td_clip, self.td_clip)
            adv_scale = 1.0
            clip_frac = float(((adv - adv_raw).abs() > 0).float().mean().item())
        else:
            adv_scale = 1.0
            clip_frac = 0.0
            adv = adv_raw
        td_loss = nn.functional.smooth_l1_loss(q_vals, q_vals.detach() + adv)

        heads = self.q(states)
        pred_gold = heads["gold"]
        pred_loot = heads["loot"]
        pred_market = heads["market"]
        pred_quest = heads["quest"]

        gold_loss = nn.functional.l1_loss(pred_gold, gold_targets)
        loot_loss = nn.functional.l1_loss(pred_loot, loot_targets)
        market_loss = nn.functional.l1_loss(pred_market, market_targets)
        quest_loss = nn.functional.l1_loss(pred_quest, quest_targets)

        total_loss = (
            td_loss
            + self.aux_lambda * (gold_loss + loot_loss)
            + self.market_lambda * market_loss
            + self.quest_lambda * quest_loss
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        if self.gradient_sync is not None:
            self.gradient_sync(self.q)
        self.optimizer.step()

        # RND predictor chase: fit visited states toward the frozen target
        # (own optimizer -- curiosity representation stays independent of
        # the Q-value trunk). Skipped when curiosity is disabled.
        obs_states = torch.tensor(
            [b["state"] for b in batch], dtype=torch.float32, device=self.device
        )
        rnd_loss = self.update_rnd(obs_states) if self._rnd_weight() > 0 else 0.0

        self.learn_step += 1
        if self.learn_step % 100 == 0:
            self.target.load_state_dict(self.q.state_dict())

        return {
            "td": float(td_loss.detach()),
            "gold": float(gold_loss.detach()),
            "loot": float(loot_loss.detach()),
            "market": float(market_loss.detach()),
            "quest": float(quest_loss.detach()),
            "rnd": rnd_loss,
            "adv_scale": adv_scale,
            "adv_clip_frac": clip_frac,
        }

    def save_weights(self, path: str | None = None) -> None:
        if path is None:
            path = str(Path(__file__).with_name("ml_weights.json"))
        tmp = str(path) + ".tmp"
        torch.save(
            {
                "q_state_dict": self.q.state_dict(),
                "target_state_dict": self.target.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "rnd_pred_state_dict": self.rnd_pred.state_dict(),
                "rnd_target_state_dict": self.rnd_target.state_dict(),
                "rnd_opt_state_dict": self.rnd_opt.state_dict(),
                "rnd_mean": self._rnd_mean,
                "rnd_var": self._rnd_var,
                "epsilon": self._epsilon(),
                "training_steps": self.t_step,
                "learn_step": self.learn_step,
                "best_score": self.best_score,
                "obs_size": OBS_SIZE,
                "n_actions": N_ACTIONS,
                "policy_input_size": self.policy_input_size,
                "her": bool(self.her),
                "version": checkpoint_version(
                    OBS_SIZE, N_ACTIONS, root=str(_REPO_ROOT)
                ),
                # #416b provenance: the conditioning is part of the
                # objective these weights were fit under, so it has to
                # travel with the weights or a resume cannot tell that
                # the loaded Q was trained against a different target
                # shape. Per-batch statistics deliberately stay out.
                "td_norm": bool(self.td_norm),
                "td_clip": float(self.td_clip),
                "noop_penalty": float(self.noop_penalty),
            },
            tmp,
        )
        import os

        os.replace(tmp, path)
        print(f"Weights saved to {path} (epsilon={self._epsilon():.3f})")

    def _load_snapshot(self):
        return {
            "q": copy.deepcopy(self.q.state_dict()),
            "target": copy.deepcopy(self.target.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "rnd_pred": copy.deepcopy(self.rnd_pred.state_dict()),
            "rnd_target": copy.deepcopy(self.rnd_target.state_dict()),
            "rnd_opt": copy.deepcopy(self.rnd_opt.state_dict()),
            "rnd_mean": self._rnd_mean,
            "rnd_var": self._rnd_var,
            "ckpt_version": self.ckpt_version,
            "t_step": self.t_step,
            "learn_step": self.learn_step,
            "best_score": self.best_score,
        }

    def _restore_load_snapshot(self, snapshot) -> None:
        # These state dicts came from the live modules, so restoring cannot
        # fail on a shape mismatch the way the checkpoint itself can.
        self.q.load_state_dict(snapshot["q"])
        self.target.load_state_dict(snapshot["target"])
        self.optimizer.load_state_dict(snapshot["optimizer"])
        self.rnd_pred.load_state_dict(snapshot["rnd_pred"])
        self.rnd_target.load_state_dict(snapshot["rnd_target"])
        self.rnd_opt.load_state_dict(snapshot["rnd_opt"])
        self._rnd_mean = snapshot["rnd_mean"]
        self._rnd_var = snapshot["rnd_var"]
        self.ckpt_version = snapshot["ckpt_version"]
        self.t_step = snapshot["t_step"]
        self.learn_step = snapshot["learn_step"]
        self.best_score = snapshot["best_score"]

    def load_weights(self, path: str | None = None) -> bool:
        if path is None:
            path = str(Path(__file__).with_name("ml_weights.json"))
        if not Path(path).exists():
            print(f"No weights file at {path}, starting fresh.")
            return False
        snapshot = self._load_snapshot()
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            refusal = checkpoint_refusal(ckpt, self.her)
            saved_width = ckpt.get("policy_input_size")
            if not refusal and not self.her and saved_width is not None:
                if int(saved_width) > OBS_SIZE:
                    refusal = (
                        f"checkpoint was saved with goal-conditioned "
                        f"policy_input_size={int(saved_width)}, this run has "
                        f"her=False and input width {OBS_SIZE}"
                    )
            if refusal:
                print(f"Refusing checkpoint {path}: {refusal}; starting fresh.")
                return False
            self.q.load_state_dict(ckpt["q_state_dict"])
            if "target_state_dict" in ckpt:
                self.target.load_state_dict(ckpt["target_state_dict"])
            else:
                self.target.load_state_dict(self.q.state_dict())
            if "optimizer_state_dict" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            # RND state: the predictor, its Adam state and the running stats
            # only mean anything against the frozen target they were fit to.
            # Load the target first, and when it is absent or mismatched keep
            # the whole RND state fresh instead of pairing an old predictor
            # with a new target (#1420). A failed load_state_dict has already
            # copied the matching tensors, so each attempt restores its
            # snapshot before giving up.
            rnd_target_ok = False
            target_before = copy.deepcopy(self.rnd_target.state_dict())
            if "rnd_target_state_dict" in ckpt:
                try:
                    self.rnd_target.load_state_dict(ckpt["rnd_target_state_dict"])
                    rnd_target_ok = True
                except RuntimeError as e:
                    self.rnd_target.load_state_dict(target_before)
                    print(f"RND target shape changed, starting fresh: {e}")
            else:
                print(
                    f"Checkpoint {path} predates RND target state; the fresh "
                    f"target defines a new novelty feature space."
                )
            rnd_pred_ok = False
            pred_before = copy.deepcopy(self.rnd_pred.state_dict())
            if rnd_target_ok and "rnd_pred_state_dict" in ckpt:
                try:
                    self.rnd_pred.load_state_dict(ckpt["rnd_pred_state_dict"])
                    rnd_pred_ok = True
                except RuntimeError as e:
                    self.rnd_pred.load_state_dict(pred_before)
                    print(f"RND predictor shape changed, starting fresh: {e}")
            if rnd_pred_ok and "rnd_opt_state_dict" in ckpt:
                try:
                    self.rnd_opt.load_state_dict(ckpt["rnd_opt_state_dict"])
                except (RuntimeError, ValueError, KeyError):
                    pass
            if rnd_pred_ok:
                self._rnd_mean = float(ckpt.get("rnd_mean", 0.0))
                self._rnd_var = float(ckpt.get("rnd_var", 1.0))
            self.ckpt_version = ckpt.get("version")
            notes = version_notes(self.ckpt_version, OBS_SIZE, N_ACTIONS)
            if notes:
                print(f"Checkpoint {path} version notes: " + "; ".join(notes))
            self.t_step = int(ckpt.get("training_steps", 0))
            self.learn_step = int(ckpt.get("learn_step", 0))
            self.best_score = float(ckpt.get("best_score", self.best_score))
            # #416b: warn when the loaded weights were fit under a
            # different conditioning than this run will use. It is not an
            # error -- warm-up still moves the objective -- but silently
            # resuming across the switch is exactly how a pilot concludes
            # normalization "does nothing" when the first N steps were
            # spent unlearning the old fit.
            saved_norm = ckpt.get("td_norm")
            if saved_norm is None:
                if self.td_norm:
                    print(
                        f"Checkpoint {path} predates td_norm provenance; it was "
                        f"fit unconditioned, this run uses td_norm=True."
                    )
            elif bool(saved_norm) != bool(self.td_norm):
                print(
                    f"Checkpoint {path} was saved with td_norm={bool(saved_norm)} "
                    f"but this run uses td_norm={bool(self.td_norm)}; the loaded "
                    f"weights were fit under a different TD conditioning."
                )
            saved_clip = ckpt.get("td_clip")
            if (
                saved_clip is not None
                and float(saved_clip) != float(self.td_clip)
                and self.td_norm
            ):
                print(
                    f"Checkpoint {path} used td_clip={float(saved_clip)}, this run "
                    f"uses {self.td_clip}."
                )
            saved_noop = ckpt.get("noop_penalty")
            if saved_noop is None:
                if self.noop_penalty:
                    print(
                        f"Checkpoint {path} predates noop penalty provenance; it "
                        f"was fit unpenalized, this run uses "
                        f"noop_penalty={self.noop_penalty}."
                    )
            elif float(saved_noop) != float(self.noop_penalty):
                print(
                    f"Checkpoint {path} was saved with "
                    f"noop_penalty={float(saved_noop)}, this run uses "
                    f"{self.noop_penalty}; the loaded weights were fit under a "
                    f"different TD target."
                )
        except Exception as e:
            # Checkpoint bytes are untrusted: a shape mismatch, a truncated
            # file, or plain garbage can surface as any number of exception
            # types across torch versions. Restore every live field first --
            # a failed load must not leave the agent half-resumed (#990).
            self._restore_load_snapshot(snapshot)
            print(
                f"Weights at {path} don't match current obs/action size "
                f"(OBS_SIZE={OBS_SIZE}, N_ACTIONS={N_ACTIONS}), starting fresh: {e}"
            )
            return False
        print(f"Weights loaded from {path}")
        return True

    def log_reset_retry(self, attempt, delay, error):
        self.last_reset_error = f"reset attempt {attempt}: {error}"
        print(
            f"[torch] {self.name}: reset failed (attempt {attempt}): "
            f"{error}; retrying in {delay:.1f}s",
            flush=True,
        )

    async def reset_env(self, env):
        """Reconnect with logged backoff and re-seed per-episode tracking.

        The retry is the #418 fix: a connection error out of reset() used to
        end the whole training run with no log line naming the character.
        """
        obs = await reset_with_retry(env, name=self.name, on_retry=self.log_reset_retry)
        self.episode_count += 1
        if self.her:
            goal = sample_goal(axes=self.her_axes)
            env.goal = goal
            self.set_goal(goal)
        self._prev_gold = float(obs.get("gold_raw", 0.0))
        self._prev_inventory_ids = set(obs.get("inv_names", []) or [])
        self._bought_items = 0
        self._prev_own_orders = []
        self._market_pending_gold = 0.0
        return obs

    async def train(self, total_steps: int, save_every: int = 500):
        _ACTIONS = ACTIONS
        # t_step survives a weight resume, so the run log needs the starting
        # offset to report this run's own steps rather than the character's
        # lifetime count (#65).
        base_steps = self.t_step

        env = TextMMOEnv(self.name, url=self.url, spawn_room=self.spawn_room)
        try:
            obs = await self.reset_env(env)
            features = flatten_obs(obs)
            epsilon = self._epsilon()

            total_reward = 0.0
            recent_rewards: list[float] = []
            action_counts: dict[int, int] = {i: 0 for i in range(N_ACTIONS)}
            quest_turnins = 0
            quest_accepts = 0
            quest2_turnins = 0
            quest2_accepts = 0
            intrinsic_total = 0.0
            achieved = [0.0] * GOAL_DIM
            step_in_episode = 0

            start_step = self.t_step
            for offset in range(total_steps):
                self.t_step = start_step + offset + 1
                epsilon = self._epsilon()
                action = self.act(features, epsilon, env.valid_action_mask())
                action_counts[action] += 1
                try:
                    next_obs, reward, done, info = await env.step(action)
                except CONNECTION_ERRORS as e:
                    # A refused write, a timed-out connect, or a send on the None
                    # socket a failed reconnect left behind. A clean server
                    # restart arrives as ConnectionClosed, which step() turns
                    # into done=True and the reset below handles. Either way
                    # there is no honest next_state, so store nothing and keep
                    # the remaining step budget (#418).
                    print(
                        f"[torch] {self.name}: step lost the connection "
                        f"({e}); reconnecting",
                        flush=True,
                    )
                    obs = await self.reset_env(env)
                    features = flatten_obs(obs)
                    achieved = [0.0] * GOAL_DIM
                    step_in_episode = 0
                    continue
                next_features = flatten_obs(next_obs)

                next_achieved = achieved
                train_reward = reward
                if self.her:
                    next_achieved = add_vectors(
                        achieved, flows_vector(info.get("reward_vector"))
                    )
                    train_reward = sparse_reward(next_achieved, self.goal)

                cur_gold = float(next_obs.get("gold_raw", self._prev_gold))
                gold_delta = cur_gold - self._prev_gold
                self._prev_gold = cur_gold

                # loot: inventory value change, but quest-aware (step 2) --
                # when this step crafted the Ancient Guardian Charm, regress
                # toward the charm's gold-terms net (turn-in gold minus the
                # merchant value of the consumed mats) instead of the naive
                # proxy. The mats would sell for quest_charm_cost() gold while
                # the turn-in pays QUEST_REWARD_GOLD, so the target is negative
                # whenever the quest is gold-costly: the head learns the
                # sell-mats-vs-quest profitability tradeoff, while the XP/score
                # upside flows through the quest head and the real reward.
                cur_inv = set(next_obs.get("inv_names", []) or [])
                prev_inv = self._prev_inventory_ids or set()
                new_items = cur_inv - prev_inv
                qinfo_early = (info or {}).get("quest") or {}
                if qinfo_early.get("crafted_charm"):
                    loot_delta = float(quest_charm_net())
                else:
                    loot_delta = 0.0
                    if new_items:
                        loot_delta = min(1.0, cur_gold) / max(1.0, len(new_items))
                self._prev_inventory_ids = cur_inv

                # market P&L, tax-aware (server takes TAX_RATE with TAX_MINIMUM
                # floor, mirrored exactly by ml_env.market_net):
                # - buying: we pay full price -> negative P&L of the fill cost;
                # - our listing filled by someone else: exact after-tax net,
                #   credited only out of gold the purse actually received, so a
                #   cancel or expiry is not booked as a sale (#1421).
                fill = (info or {}).get("market_fill") or {}
                buy_cost = 0.0
                if fill.get("side") == "buy" and fill.get("cost", 0.0) > 0:
                    buy_cost = float(fill["cost"])
                    self._bought_items += 1
                sale_pnl, self._market_pending_gold = attribute_market_pnl(
                    self._prev_own_orders,
                    info.get("own_orders"),
                    # The buy outflow is known, so undo it before asking whether
                    # the purse rose: a sale can land on the same step as a buy.
                    gold_delta + buy_cost,
                    self._market_pending_gold,
                    next_obs.get("inv_names"),
                )
                market_pnl = sale_pnl - buy_cost
                self._prev_own_orders = info.get("own_orders") or []

                # quest reward target: each turn-in pays its fixed score points
                # via the server (already inside `reward` above); the quest head
                # regresses toward the summed fixed value on turn-in steps so the
                # trunk learns both quests' stage encoding.
                qinfo = (info or {}).get("quest") or {}
                byq = qinfo.get("by_quest") or {}
                guard_turned = bool((byq.get("guard_charm") or {}).get("turned_in"))
                delver_turned = bool((byq.get("delver") or {}).get("turned_in"))
                guard_accepted = bool((byq.get("guard_charm") or {}).get("accepted"))
                delver_accepted = bool((byq.get("delver") or {}).get("accepted"))
                remedy_turned = bool((byq.get("remedy") or {}).get("turned_in"))
                tonic_turned = bool((byq.get("tonic") or {}).get("turned_in"))
                remedy_accepted = bool((byq.get("remedy") or {}).get("accepted"))
                tonic_accepted = bool((byq.get("tonic") or {}).get("accepted"))
                quest_reward = (
                    (float(QUEST_REWARD_POINTS) if guard_turned else 0.0)
                    + (float(QUEST_DELVER_REWARD_POINTS) if delver_turned else 0.0)
                    + (
                        float(QUESTS["remedy"]["reward_points"])
                        if remedy_turned
                        else 0.0
                    )
                    + (float(QUESTS["tonic"]["reward_points"]) if tonic_turned else 0.0)
                )
                if guard_turned:
                    quest_turnins += 1
                if delver_turned:
                    quest2_turnins += 1
                if guard_accepted:
                    quest_accepts += 1
                if delver_accepted:
                    quest2_accepts += 1

                # quest-gated exploration bonus (step 1): accept and progress
                # transitions only -- turn-ins already pay real score. The state
                # machine enforces order (can't re-accept while active, can't
                # re-craft while flagged), so the bonus bootstraps chains
                # without becoming a farmable substitute for turn-ins.
                quest_intrinsic = 0.0
                if (
                    guard_accepted
                    or delver_accepted
                    or remedy_accepted
                    or tonic_accepted
                ):
                    quest_intrinsic += self.intrinsic_accept
                if qinfo.get("crafted_charm") or qinfo.get("delver_became_ready"):
                    quest_intrinsic += self.intrinsic_progress
                intrinsic_total += quest_intrinsic

                # RND curiosity on the post-step observation (novel states pay
                # more; the predictor fit in learn() makes them familiar).
                rnd_bonus = (
                    self.rnd_bonus(next_features) if self._rnd_weight() > 0 else 0.0
                )

                transition = {
                    "state": features,
                    "action": action,
                    "reward": train_reward,
                    "next_state": next_features,
                    "next_mask": env.valid_action_mask(),
                    "done": done,
                    "gold_delta": gold_delta,
                    "loot_delta": loot_delta,
                    "market_pnl": market_pnl,
                    "quest_reward": quest_reward,
                    "quest_intrinsic": quest_intrinsic,
                    "rnd_bonus": rnd_bonus,
                }
                if self.her:
                    transition.update(
                        goal=list(self.goal),
                        achieved=list(achieved),
                        next_achieved=list(next_achieved),
                        score_reward=reward,
                        episode=self.episode_count,
                        step=step_in_episode,
                    )
                self.store(transition)
                achieved = next_achieved
                step_in_episode += 1

                total_reward += reward
                recent_rewards.append(reward)
                if len(recent_rewards) > 200:
                    recent_rewards.pop(0)

                features, obs = next_features, next_obs

                # Learning step (learn() self-gates on minibatch fill, #222).
                losses = self.learn()

                if self.t_step % 50 == 0:
                    avg_recent = sum(recent_rewards) / len(recent_rewards)
                    print(
                        f"step {self.t_step:>6}  eps={epsilon:.3f}  score={obs['score_raw']:.2f}  "
                        f"avg_reward(last {len(recent_rewards)})={avg_recent:+.4f}  "
                        f"room={obs['room_id']}  quest={obs.get('quest_stage', '?')}/{obs.get('quest2_stage', '?')}  "
                        f"quests(acc/turn)={quest_accepts}/{quest_turnins} "
                        f"delver(acc/turn)={quest2_accepts}/{quest2_turnins} intr={intrinsic_total:.1f}  "
                        f"losses(TD/Gold/Loot/Mkt/Qst/Rnd)={_fmt_loss(losses['td'])}/{_fmt_loss(losses['gold'])}/{_fmt_loss(losses['loot'])}/{_fmt_loss(losses['market'])}/{_fmt_loss(losses['quest'])}/{_fmt_loss(losses['rnd'])}"
                    )
                    if losses.get("adv_scale") is not None:
                        print(
                            f"         adv_scale={losses['adv_scale']:.4f}  "
                            f"clipped={losses['adv_clip_frac'] * 100:.1f}% of batch"
                        )
                    if self.run is not None:
                        # The loss components are the only per-step numbers this
                        # trainer produces, and they never reached disk before
                        # (#65): a run comparison is loss curves or nothing.
                        self.run.record(
                            steps=self.t_step - base_steps,
                            total_steps=self.t_step,
                            score=obs["score_raw"],
                            avg_reward=avg_recent,
                            td_loss=_round_or_none(losses.get("td")),
                            rnd_loss=_round_or_none(losses.get("rnd")),
                        )

                if self.t_step % save_every == 0:
                    self.save_weights()
                    if obs["score_raw"] > self.best_score:
                        self.best_score = obs["score_raw"]
                        self.save_weights(str(Path(__file__).with_name("ml_best.json")))
                        print(
                            f"\nNew best score {self.best_score:.2f} -> saved ml_best.json"
                        )

                if done:
                    obs = await self.reset_env(env)
                    features = flatten_obs(obs)
                    epsilon = self._epsilon()
                    achieved = [0.0] * GOAL_DIM
                    step_in_episode = 0

            self.save_weights()
            print(f"\nTraining finished after {self.t_step} steps.")
            print(
                f"Final score: {obs['score_raw']:.2f}  Total reward: {total_reward:.2f}"
            )
            print(f"Quest accepts: {quest_accepts}  Quest turn-ins: {quest_turnins}")
            print(
                f"Delver accepts: {quest2_accepts}  Delver turn-ins: {quest2_turnins}"
            )
            print(f"Intrinsic exploration bonus total: {intrinsic_total:.1f}")
            print(
                "Action usage:",
                {_ACTIONS[i]: c for i, c in enumerate(action_counts) if c},
            )
            print(
                "Weights saved to torch_agents/ml_weights.json (separate from ml/ml_weights.json)"
            )
            if self.run is not None:
                self.run.finish(
                    steps=self.t_step - base_steps,
                    total_steps=self.t_step,
                    score=obs["score_raw"],
                    best_score=(
                        None if self.best_score == float("-inf") else self.best_score
                    ),
                    total_reward=total_reward,
                )
                print(f"[dqn] run {self.run.run_id} -> {self.run.manifest['status']}")
        except BaseException as exc:
            # Ctrl-C and CancelledError are BaseExceptions: an interrupted
            # run must still close the env and stop reporting as running
            # (#1423).
            if self.run is not None and self.run.manifest.get("status") == "running":
                self.run.finish("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            await env.close()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


async def _demo():
    from ml_env import (
        ACTIONS,
        N_ACTIONS,
        QUESTS,
        flatten_obs,
        quest_charm_net,
    )

    env = TextMMOEnv("TorchDemo")
    obs = await env.reset()
    flat = flatten_obs(obs)
    print(f"Observation size: {len(flat)} floats, {N_ACTIONS} actions")
    print(f"Action space: {ACTIONS[:5]}... (first 5 of {N_ACTIONS})")
    print(
        f"Quest catalog: {list(QUESTS)} (guard_charm: accept->craft charm->turn in; "
        f"delver: accept->clear floors->turn in; both repeatable)"
    )
    print(
        f"Charm econ: mats cost {quest_charm_cost()}g at merchant vs quest gold "
        f"{QUESTS['guard_charm']['reward_gold']}g -> net {quest_charm_net():+}g (XP/score upside separate)"
    )
    print(
        f"Quest stage now: {obs.get('quest_stage')}/{obs.get('quest2_stage')}  giver_here={obs.get('quest_giver_here')}"
    )

    action = random.randrange(N_ACTIONS)
    print(f"Sample action: {ACTIONS[action]}")
    next_obs, reward, done, info = await env.step(action)
    print(f"Step reward: {reward:+.3f}  done={done}  quest={info.get('quest')}")
    await env.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PyTorch DQN agent for the text MMO.")
    parser.add_argument(
        "--demo", action="store_true", help="quick smoke-test: one random env step"
    )
    parser.add_argument(
        "--name",
        default="TorchBot",
        help="character name (reuse across runs to keep training)",
    )
    parser.add_argument(
        "--url", default="ws://localhost:8765", help="game WebSocket URL"
    )
    parser.add_argument(
        "--steps", type=int, default=2000, help="total training steps this run"
    )
    parser.add_argument(
        "--save-every", type=int, default=500, help="checkpoint weights every N steps"
    )
    parser.add_argument(
        "--rnd-lambda",
        type=float,
        default=0.1,
        help="RND curiosity start weight (0 disables)",
    )
    parser.add_argument(
        "--rnd-lambda-min",
        type=float,
        default=0.1,
        help="RND curiosity floor after decay",
    )
    parser.add_argument(
        "--rnd-decay-steps",
        type=int,
        default=100000,
        help="linear start->floor horizon in training steps",
    )
    parser.add_argument(
        "--rnd-lr", type=float, default=1e-3, help="RND predictor learning rate"
    )
    parser.add_argument(
        "--spawn-room",
        default=None,
        help="walk here after login instead of the server's start room (#417); "
        "use safe_spread_rooms() in ml_env to pick from the safe pool",
    )
    parser.add_argument(
        "--her",
        action="store_true",
        default=False,
        help="goal-conditioned Q learning with hindsight replay (#39); "
        "widens the policy input and refuses plain checkpoints",
    )
    parser.add_argument(
        "--her-social",
        action="store_true",
        default=False,
        help="include social goals with her=True; the run needs an actual party",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed (python + torch) recorded in the run record (#65)",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="run-record index directory (default <repo>/runs)",
    )
    parser.add_argument(
        "--no-run-record",
        dest="run_record",
        action="store_false",
        default=True,
        help="do not write a run record to the dashboard index (#65)",
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be >= 0")
    if args.save_every < 1:
        parser.error("--save-every must be >= 1")
    for name in ("rnd_lambda", "rnd_lambda_min"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and >= 0")

    if args.demo:
        asyncio.run(_demo())
        return
    # Before the agent builds its networks.
    seed_everything(args.seed)
    agent = TorchDQNAgent(
        name=args.name,
        url=args.url,
        rnd_lambda=args.rnd_lambda,
        rnd_lambda_min=args.rnd_lambda_min,
        rnd_decay_steps=args.rnd_decay_steps,
        rnd_lr=args.rnd_lr,
        spawn_room=args.spawn_room,
        her=getattr(args, "her", False),
        her_social=getattr(args, "her_social", False),
    )
    agent.load_weights()
    if args.run_record:
        run = start_run(
            "dqn",
            root=args.runs_dir or None,
            label=args.name,
            seed=args.seed,
            hparams=vars(args),
            checkpoint=str(Path(__file__).with_name("ml_weights.json")),
        )
        agent.run = run
        print(f"[dqn] run record: {run.run_id} ({run.path})")
    asyncio.run(agent.train(total_steps=args.steps, save_every=args.save_every))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ConnectionError) as e:
        print(f"Could not reach the server: {e}")
        print("Start the engine first: python src/start.py (or python src/server.py)")
