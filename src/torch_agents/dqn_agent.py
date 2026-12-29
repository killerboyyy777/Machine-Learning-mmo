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
  - Save/load weights: <data dir>/ml_torch_weights.pt (torch.save format,
    separate from the JSON weights used by ml_client.py); torch_farm.py
    defaults to ml_farm_weights.pt / ml_farm_best.pt instead, reading the
    pre-rename .json names when only those exist. The pre-split shared
    ml_weights.json / ml_best.json are still read when the new files are
    absent, and never written. The data dir is TEXTMMO_DATA_DIR or the
    working directory, never the installed package.
    Note:
    obs/action growth (quest blocks, new actions) changes OBS_SIZE/N_ACTIONS,
    so older checkpoints need retraining (load warns instead of crashing on
    shape mismatch).
"""

import asyncio
import bisect
import math
import random
import sys
from pathlib import Path

# Allow running as `python src/torch_agents/dqn_agent.py` from the repo root
# without extra PYTHONPATH setup: the Gym-style env lives in the sibling ml/
# folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
import checkpoint  # noqa: E402
from shaping import TransitionShaper  # noqa: E402

import torch
from ml_env import (
    ACTIONS,
    CONNECTION_ERRORS,
    N_ACTIONS,
    OBS_SIZE,
    TextMMOEnv,
    flatten_obs,
    quest_charm_cost,
    reset_with_retry,
)
from gcrl import (
    GOAL_DIM,
    GROUP_AXES,
    add_vectors,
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

# The single-agent loop's peak snapshot, written beside its weights.
BEST_WEIGHTS = checkpoint.default_best_path()
# How often the target network catches up with the online one.
TARGET_REFRESH_STEPS = 100


def load_startup_weights(agent):
    """Resume the single agent like the farm: primary, then best.

    The best file is written between primary saves, so a crash can leave it
    as the only checkpoint. Loading just the primary resumed random weights
    while train() adopted the best peak, and a later worse score never
    replaced the file (#2016).
    """
    best = checkpoint.resolve_read_path(agent.best_weights)
    loaded, from_best = checkpoint.resume(agent, agent.weights, best)
    if from_best:
        print(f"No primary checkpoint; resumed the best policy from {best}")
    return loaded


def _fmt_loss(v) -> str:
    """Format a loss component that is None while the replay buffer warms up."""
    return f"{v:.3f}" if v is not None else "warmup"


def _round_or_none(v):
    """Loss components are None until the buffer warms up; a float is rounded
    for the run log so the JSONL stays small and diffable (#65)."""
    return None if v is None else round(float(v), 6)


def _noop_mask(states, next_states, terminals):
    """Penalty weight for unchanged, non-terminal transitions.

    A terminal row has no future to penalize, so it is excluded (#1151).
    """
    same = torch.all(states == next_states, dim=1).float()
    return same * (1.0 - terminals)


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
        # Same trunk and Q head as forward(), without building the four
        # auxiliary heads a caller of get_q never reads.
        return self.q_head(self.trunk(x))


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
        # Per-worker checkpoint pair. The batch loop runs four trainers in
        # one data directory, so a shared pair made them overwrite each
        # other's weights and best snapshot.
        weights: str | None = None,
        best_weights: str | None = None,
    ):
        self.name = name
        self.url = url
        self.device = torch.device(checkpoint.resolve_device(device))
        self._weights = weights
        self._best_weights = best_weights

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

        # foreach batches the per-parameter elementwise updates into one
        # kernel per tensor list: same arithmetic per tensor, several times
        # faster on the CPU farm's many small layers.
        self.optimizer = optim.Adam(self.q.parameters(), lr=alpha, foreach=True)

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
        self.rnd_opt = optim.Adam(self.rnd_pred.parameters(), lr=rnd_lr, foreach=True)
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
        # Filled slots, capped at the buffer size: sampling reads this instead
        # of scanning for None on every learn (#1623).
        self.replay_filled = 0
        # episode -> ([steps], [transitions]) kept sorted by store(), so
        # learn() does not rebuild and re-sort the whole buffer (#1623).
        self._episode_index = {}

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

        # Auxiliary targets and their per-episode context, shared with the farm.
        self.shaper = TransitionShaper()

    @property
    def weights(self) -> str:
        """The checkpoint this agent resumes and saves."""
        return self._weights or checkpoint.default_weights_path()

    @property
    def best_weights(self) -> str:
        """The peak snapshot, beside the weights unless the caller names one."""
        if self._best_weights is not None:
            return self._best_weights
        if self._weights is None:
            return BEST_WEIGHTS
        path = Path(self.weights)
        return str(path.with_name(path.stem + "_best" + path.suffix))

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
            # One conversion for the whole row: indexing a float list keeps
            # the same values and the same first-max tie break as
            # q_vals[a].item(), without a tensor op per action.
            q_list = q_vals.tolist()
            best = max(valid, key=q_list.__getitem__)
        return int(best)

    def _rnd_weight(self) -> float:
        """Effective curiosity weight: linear start->floor over
        rnd_decay_steps by t_step (mirrors _epsilon). Zero start disables."""
        if self.rnd_lambda <= 0:
            return 0.0
        progress = min(1.0, self.t_step / max(1, self.rnd_decay_steps))
        return self.rnd_lambda + (self.rnd_lambda_min - self.rnd_lambda) * progress

    def _rnd_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-row mean-squared prediction error (no grad).

        The bonus is a reward scalar, never differentiated, so the predictor
        pass builds no graph here either.
        """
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
        # Cancellation (or an old checkpoint) can push the running variance
        # below zero, where the square root is complex (#1790).
        std = max(1e-4, max(0.0, self._rnd_var) ** 0.5)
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
        # A transition is sampled many times over its replay lifetime, so the
        # list-to-tensor conversion happens once here instead of on every
        # learn(). Values are unchanged: the same float32 rows come out.
        for key in ("state", "next_state"):
            value = transition.get(key)
            if value is not None and (
                not torch.is_tensor(value) or value.dtype != torch.float32
            ):
                transition[key] = torch.as_tensor(value, dtype=torch.float32)
        mask = transition.get("next_mask")
        if mask is not None and not torch.is_tensor(mask):
            transition["next_mask"] = torch.as_tensor(mask, dtype=torch.float32)
        old = self.replay[self.replay_idx]
        # The per-episode index only serves the HER rescan (#1623); keeping
        # it on the default path costs an O(replay_size) shift per step
        # (#1792).
        if self.her and old is not None:
            self._episode_index_remove(old)
        self.replay[self.replay_idx] = transition
        self.replay_idx = (self.replay_idx + 1) % self.replay_size
        self.replay_filled = min(self.replay_filled + 1, self.replay_size)
        if self.her:
            self._episode_index_add(transition)

    def _episode_index_add(self, transition):
        steps, items = self._episode_index.setdefault(
            transition.get("episode"), ([], [])
        )
        step = transition.get("step", -1)
        pos = bisect.bisect_right(steps, step)
        steps.insert(pos, step)
        items.insert(pos, transition)

    def _episode_index_remove(self, transition):
        episode = transition.get("episode")
        entry = self._episode_index.get(episode)
        if entry is None:
            return
        steps, items = entry
        step = transition.get("step", -1)
        pos = bisect.bisect_left(steps, step)
        while pos < len(items) and steps[pos] == step and items[pos] is not transition:
            pos += 1
        if pos < len(items) and items[pos] is transition:
            del steps[pos]
            del items[pos]
        if not steps:
            del self._episode_index[episode]

    def sync_gradients(self) -> None:
        """Apply the reduced update for a step with no local learn."""
        if self.gradient_sync is None:
            return
        self.gradient_sync(self.q, zero=True)
        # A peer's learn still arrives here as the averaged gradient, and
        # dropping it would leave the ranks with different weights. When no
        # rank contributed, the buffer is all zeros: stepping Adam then moved
        # every weight on stale momentum and advanced its counter (#2129).
        params = [p for p in self.q.parameters() if p.grad is not None]
        if not any(param.grad.count_nonzero() for param in params):
            return
        self.optimizer.step()

    def refresh_target(self) -> None:
        """Copy the online network into the target."""
        self.target.load_state_dict(self.q.state_dict())

    def _refresh_target_if_due(self) -> None:
        if self.learn_step % TARGET_REFRESH_STEPS == 0:
            self.refresh_target()

    def adopt_learn_step(self, step: int) -> None:
        """Follow a shared learning-step count and refresh at the cadence.

        Distributed ranks call this with the collective count instead of
        counting their own learns: a skipped learn must not move one rank's
        target refresh.
        """
        self.learn_step = step
        self._refresh_target_if_due()

    def advance_learn_step(self) -> None:
        """Count one local learning step (single-process runs)."""
        self.learn_step += 1
        self._refresh_target_if_due()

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
        if self.replay_filled < self.batch_size:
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
        indices = random.sample(range(self.replay_filled), self.batch_size)
        batch = [self.replay[i] for i in indices]

        # HER is additive: the sampled transitions stay in the batch, and a
        # failed transition gains copies of the suffix that reaches a goal it
        # observed later. Relabelling only the earlier transition leaves the
        # step that satisfied the goal without a hindsight success reward.
        if self.her:
            relabeled = []
            seen = set()
            started = set()
            segments = {}
            index = self._episode_index
            for t in batch:
                if t.get("done") or float(t.get("reward", 0.0)) != 0.0:
                    continue
                if not t.get("next_achieved"):
                    continue
                future = sample_her_candidate(her_candidates(batch, t))
                if future is None:
                    continue
                achieved = list(future["next_achieved"])
                goal_key = tuple(float(v) for v in achieved)
                marker = (id(t), goal_key)
                if marker in started:
                    continue
                started.add(marker)
                segment_key = (t.get("episode"), goal_key)
                segment = None
                cached = segments.get(segment_key)
                if cached is not None:
                    offset = next((i for i, row in enumerate(cached) if row is t), None)
                    # her_segment skips the starting row and same-step rows
                    # via bisect_right, so a cached suffix is only reusable
                    # when its next row has a strictly greater step.
                    if (
                        offset is not None
                        and offset + 1 < len(cached)
                        and cached[offset + 1].get("step", -1) > t.get("step", -1)
                    ):
                        segment = cached[offset:]
                if segment is None:
                    segment = her_segment(self.replay, t, achieved, index=index)
                    if segment and segment_key not in segments:
                        segments[segment_key] = segment
                for original in segment:
                    marker = (id(original), goal_key)
                    if marker in seen:
                        continue
                    seen.add(marker)
                    relabeled.append(her_relabel(original, achieved))
            batch = batch + relabeled

        obs_states = torch.stack(
            [torch.as_tensor(b["state"], dtype=torch.float32) for b in batch]
        ).to(self.device)
        next_states = torch.stack(
            [torch.as_tensor(b["next_state"], dtype=torch.float32) for b in batch]
        ).to(self.device)
        if self.her:
            goals = torch.tensor(
                [b.get("goal", self.goal) for b in batch],
                dtype=torch.float32,
                device=self.device,
            )
            states = torch.cat((obs_states, goals), dim=1)
            next_states = torch.cat((next_states, goals), dim=1)
        else:
            states = obs_states
        actions = torch.tensor(
            [b["action"] for b in batch], dtype=torch.int64, device=self.device
        )
        rewards = torch.tensor(
            [b["reward"] for b in batch], dtype=torch.float32, device=self.device
        )
        dones = torch.tensor(
            [b["done"] for b in batch], dtype=torch.float32, device=self.device
        )
        trunc = torch.tensor(
            [bool(b.get("truncated", False)) for b in batch],
            dtype=torch.float32,
            device=self.device,
        )
        # A step-capped episode is done for bookkeeping only: the character
        # persists, so TD bootstrap and no-op penalty must keep its future
        # (#2535).
        terminals = dones * (1.0 - trunc)
        # The no-op mask and the bootstrap cut only matter when a penalty is
        # configured; at the default 0.0 both terms are exactly zero.
        noop = _noop_mask(states, next_states, terminals) if self.noop_penalty else None
        next_masks = torch.stack(
            [
                (
                    b["next_mask"]
                    if b.get("next_mask") is not None
                    else torch.ones(N_ACTIONS)
                )
                for b in batch
            ]
        ).to(self.device)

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
        # One forward feeds both the TD loss and the auxiliary heads below:
        # a second pass over the same states recomputed the identical Q rows.
        heads = self.q(states)
        q_vals = heads["q"].gather(1, actions.unsqueeze(1)).squeeze(1)

        # r = score + quest-intrinsic + RND curiosity (the exploration
        # bonuses ride the TD target; the predictor itself trains below).
        # Turn-in points already live inside `rewards` (score-delta), so
        # quest_targets must NOT ride the TD target too (#378); they
        # supervise the aux quest head only.
        rnd_weight = self._rnd_weight()
        shaped = (
            rewards
            + self.intrinsic_lambda * intrinsic_targets
            + rnd_weight * rnd_targets
        )
        if noop is not None:
            shaped = shaped - self.noop_penalty * noop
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
            if noop is not None and self.noop_penalty > 0.0:
                td_targets = shaped + self.gamma * target_q * (1.0 - terminals) * (
                    1.0 - noop
                )
            else:
                td_targets = shaped + self.gamma * target_q * (1.0 - terminals)

        # #416b: fit q toward its own value plus a per-batch normalized,
        # clipped advantage. Normalizing the residual (not the target)
        # keeps the Bellman backup and the absolute value scale intact,
        # which a centered target would destroy: centering td_targets
        # would make every state's target zero-mean and unlearnable.
        adv_raw = td_targets - q_vals.detach()
        if self.td_norm:
            # #416b NaN guard. std() defaults to the unbiased estimator, which
            # divides by n-1: a batch of one returns NaN, and that NaN would
            # reach the loss and then the weights, so a single short minibatch
            # silently ends the run. The population std is the right
            # denominator for a batch statistic regardless.
            adv_std = (
                float(adv_raw.std(unbiased=False).item())
                if adv_raw.numel() >= 2
                else 0.0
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
        # the Q-value trunk). Skipped when curiosity is disabled. Without
        # HER, states already holds exactly these rows.
        rnd_loss = 0.0
        if rnd_weight > 0:
            rnd_loss = self.update_rnd(obs_states)

        if self.gradient_sync is None:
            self.advance_learn_step()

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
        checkpoint.save(self, path or self.weights)

    def _save_or_skip(self, path=None, label="checkpoint") -> bool:
        """Save unless a reader holds the file open, as the farm does (#2017, #2137)."""
        try:
            self.save_weights(path)
        except PermissionError as e:
            print(f"[torch] {label} skipped: {e}", flush=True)
            return False
        return True

    def load_weights(self, path: str | None = None) -> bool:
        return checkpoint.load(self, path or self.weights)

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
        self.shaper.reset(obs)
        return obs

    async def train(self, total_steps: int, save_every: int = 500):
        _ACTIONS = ACTIONS
        # t_step survives a weight resume, so the run log needs the starting
        # offset to report this run's own steps rather than the character's
        # lifetime count (#65).
        base_steps = self.t_step
        # The best file is written between primary saves; after a crash its
        # peak is ahead of the primary's best_score, so seed from both or a
        # later worse score overwrites it (#1512).
        self.best_score = max(
            self.best_score, checkpoint.read_best_score(self.best_weights, self)
        )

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

                targets = self.shaper.shape(self, next_obs, next_features, info)
                if targets.guard_turned:
                    quest_turnins += 1
                if targets.delver_turned:
                    quest2_turnins += 1
                if targets.guard_accepted:
                    quest_accepts += 1
                if targets.delver_accepted:
                    quest2_accepts += 1
                intrinsic_total += targets.quest_intrinsic

                transition = {
                    "state": features,
                    "action": action,
                    "reward": train_reward,
                    "next_state": next_features,
                    "next_mask": env.valid_action_mask(),
                    "done": done,
                    "gold_delta": targets.gold_delta,
                    "loot_delta": targets.loot_delta,
                    "market_pnl": targets.market_pnl,
                    "quest_reward": targets.quest_reward,
                    "quest_intrinsic": targets.quest_intrinsic,
                    "rnd_bonus": targets.rnd_bonus,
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

                if obs["score_raw"] > self.best_score:
                    # Save the peak when it happens, not at the next boundary:
                    # a best between boundaries was lost, and the boundary's
                    # own (possibly worse) score could replace it (#1733).
                    self.best_score = obs["score_raw"]
                    if self._save_or_skip(self.best_weights, "best checkpoint"):
                        print(
                            f"\nNew best score {self.best_score:.2f} -> saved {self.best_weights}"
                        )

                if self.t_step % save_every == 0:
                    self._save_or_skip()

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
                f"Weights saved to {self.weights} "
                "(separate from the linear trainers' ml_weights.json)"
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


# The epsilon schedule is tuned for long runs: 50k steps to decay. A default
# 2k-step run is almost fully random for its whole life (#2414), so a CLI that
# knows its step budget decays over the run instead, never longer than the
# historical horizon.
EPSILON_DECAY_MAX = 50000


def epsilon_decay_for_steps(steps):
    """Epsilon decay horizon for a run of ``steps`` (0 = run until stopped)."""
    if steps and steps > 0:
        return min(int(steps), EPSILON_DECAY_MAX)
    return EPSILON_DECAY_MAX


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
        "--epsilon-start",
        type=float,
        default=1.0,
        help="exploration rate at step 0",
    )
    parser.add_argument(
        "--epsilon-end",
        type=float,
        default=0.05,
        help="exploration floor the schedule decays to",
    )
    parser.add_argument(
        "--epsilon-decay-steps",
        type=int,
        default=None,
        help="steps from --epsilon-start to --epsilon-end "
        f"(default: fits --steps, never more than {EPSILON_DECAY_MAX})",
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
        "--weights",
        default=None,
        help="checkpoint file to resume and save (default beside the server's data)",
    )
    parser.add_argument(
        "--best-weights",
        default=None,
        help="peak snapshot file, written beside --weights by default",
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
    if not (0.0 <= args.epsilon_start <= 1.0 and 0.0 <= args.epsilon_end <= 1.0):
        parser.error("--epsilon-start and --epsilon-end must be in [0, 1]")
    if args.epsilon_end > args.epsilon_start:
        parser.error("--epsilon-end must not exceed --epsilon-start")
    if args.epsilon_decay_steps is None:
        args.epsilon_decay_steps = epsilon_decay_for_steps(args.steps)
    if args.epsilon_decay_steps < 1:
        parser.error("--epsilon-decay-steps must be >= 1")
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
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        rnd_lambda=args.rnd_lambda,
        rnd_lambda_min=args.rnd_lambda_min,
        rnd_decay_steps=args.rnd_decay_steps,
        rnd_lr=args.rnd_lr,
        spawn_room=args.spawn_room,
        her=getattr(args, "her", False),
        her_social=getattr(args, "her_social", False),
        weights=args.weights,
        best_weights=args.best_weights,
    )
    load_startup_weights(agent)
    if args.run_record:
        run = start_run(
            "dqn",
            root=args.runs_dir or None,
            label=args.name,
            seed=args.seed,
            hparams=vars(args),
            checkpoint=agent.weights,
        )
        agent.run = run
        print(f"[dqn] run record: {run.run_id} ({run.path})")
    asyncio.run(agent.train(total_steps=args.steps, save_every=args.save_every))


def cli():
    """Entry point: an unreachable server is a named exit, not a success."""
    try:
        main()
    except OSError as exc:
        # A local file failure keeps its traceback and its own exit code;
        # only an unreachable server gets the friendly message (#2132).
        if checkpoint.is_local_io_error(exc):
            raise
        print(f"Could not reach the server: {exc}")
        print("Start the engine first: python src/start.py (or python src/server.py)")
        raise SystemExit(2) from None


if __name__ == "__main__":
    cli()
