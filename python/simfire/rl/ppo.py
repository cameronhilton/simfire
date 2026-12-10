"""A compact PPO trainer for :class:`~simfire.rl.task.FireTask` (needs the ``train`` extra).

The policy sees an egocentric window around each resource. Actions are local moves, so a
view centered on the resource generalizes across positions and map sizes much better than
the whole grid. Every resource in a task is a separate sample of one shared policy, so
multi-resource tasks train the same way (parameter sharing).

Train with ``simfire rl-train`` or :func:`train`, and score the result against the
baselines with ``simfire rl-baselines --checkpoint``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from simfire.rl.task import N_MOVES, FireTask, TaskConfig

WINDOW = 33  # egocentric view, cells (odd)


def egocentric(task: FireTask, agent: int, window: int = WINDOW) -> np.ndarray:
    """(channels + 1, window, window) view centered on ``agent``. The extra channel marks
    cells outside the map."""
    grid = task.observation(agent)
    c, n, _ = grid.shape
    r = window // 2
    out = np.zeros((c + 1, window, window), np.float32)
    out[c] = 1.0
    x, y = task.positions[agent]
    x0, y0 = x - r, y - r
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(n, x0 + window), min(n, y0 + window)
    out[:c, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = grid[:, sy0:sy1, sx0:sx1]
    out[c, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = 0.0
    return out


def features(task: FireTask) -> tuple[np.ndarray, np.ndarray]:
    """Per-resource (views, wind) for the task's current state."""
    views = np.stack([egocentric(task, i) for i in range(task.config.n_agents)])
    wind = np.repeat(task.wind_vector()[None], task.config.n_agents, 0)
    return views, wind


class ActorCritic(nn.Module):
    def __init__(self, channels: int = FireTask.N_CHANNELS + 1, window: int = WINDOW):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.encoder(torch.zeros(1, channels, window, window)).shape[1]
        self.trunk = nn.Sequential(nn.Linear(flat + 3, 256), nn.ReLU())
        self.move = nn.Linear(256, N_MOVES)
        self.dig = nn.Linear(256, 2)
        self.value = nn.Linear(256, 1)

    def forward(self, views: torch.Tensor, wind: torch.Tensor):
        h = self.trunk(torch.cat([self.encoder(views), wind], 1))
        return self.move(h), self.dig(h), self.value(h).squeeze(-1)

    def dist(self, views, wind):
        move, dig, value = self(views, wind)
        return (
            torch.distributions.Categorical(logits=move),
            torch.distributions.Categorical(logits=dig),
            value,
        )


@dataclass
class PPOConfig:
    total_steps: int = 500_000
    n_envs: int = 16
    rollout: int = 128
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    reward_scale: float = 0.1
    seed: int = 0
    device: str = "auto"


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(
    task_config: TaskConfig | None = None,
    config: PPOConfig | None = None,
    *,
    log=print,
) -> tuple[ActorCritic, list[dict]]:
    """Train a policy; returns it and a log of per-iteration statistics."""
    tc = task_config or TaskConfig()
    pc = config or PPOConfig()
    device = pick_device(pc.device)
    torch.manual_seed(pc.seed)
    rng = np.random.default_rng(pc.seed)
    net = ActorCritic().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=pc.lr, eps=1e-5)

    tasks = [FireTask(tc) for _ in range(pc.n_envs)]
    for t in tasks:
        t.reset(seed=int(rng.integers(2**31)))
    a = tc.n_agents
    n = pc.n_envs * a  # samples per step (resources share the policy and the reward)
    shape = (pc.rollout, n)
    views_buf = np.zeros((*shape, FireTask.N_CHANNELS + 1, WINDOW, WINDOW), np.float32)
    wind_buf = np.zeros((*shape, 3), np.float32)
    move_buf = np.zeros(shape, np.int64)
    dig_buf = np.zeros(shape, np.int64)
    logp_buf = np.zeros(shape, np.float32)
    value_buf = np.zeros(shape, np.float32)
    reward_buf = np.zeros(shape, np.float32)
    done_buf = np.zeros(shape, np.float32)

    history: list[dict] = []
    episode_returns: list[float] = []
    episode_saved: list[float] = []
    running = np.zeros(pc.n_envs)
    steps, start = 0, time.perf_counter()
    iterations = max(1, pc.total_steps // (pc.rollout * pc.n_envs))
    for it in range(iterations):
        # Linear learning-rate decay.
        for g in opt.param_groups:
            g["lr"] = pc.lr * (1 - it / iterations)
        for s in range(pc.rollout):
            obs = [features(t) for t in tasks]
            views = np.concatenate([o[0] for o in obs])
            wind = np.concatenate([o[1] for o in obs])
            with torch.no_grad():
                dm, dd, v = net.dist(
                    torch.from_numpy(views).to(device), torch.from_numpy(wind).to(device)
                )
                move, dig = dm.sample(), dd.sample()
                logp = dm.log_prob(move) + dd.log_prob(dig)
            views_buf[s], wind_buf[s] = views, wind
            move_buf[s], dig_buf[s] = move.cpu().numpy(), dig.cpu().numpy()
            logp_buf[s], value_buf[s] = logp.cpu().numpy(), v.cpu().numpy()
            actions = np.stack([move_buf[s], dig_buf[s]], 1).reshape(pc.n_envs, a, 2)
            for e, t in enumerate(tasks):
                r, term, trunc, info = t.step(actions[e])
                running[e] += r
                reward_buf[s, e * a : (e + 1) * a] = r * pc.reward_scale
                if term or trunc:
                    # Truncation at the horizon is treated as terminal: the horizon is part
                    # of the task (the reward is defined against a fixed-length baseline).
                    done_buf[s, e * a : (e + 1) * a] = 1.0
                    episode_returns.append(running[e])
                    episode_saved.append(info["saved_ha"])
                    running[e] = 0.0
                    t.reset(seed=int(rng.integers(2**31)))
                else:
                    done_buf[s, e * a : (e + 1) * a] = 0.0
            steps += pc.n_envs

        # Bootstrap and GAE.
        obs = [features(t) for t in tasks]
        with torch.no_grad():
            _, _, last = net(
                torch.from_numpy(np.concatenate([o[0] for o in obs])).to(device),
                torch.from_numpy(np.concatenate([o[1] for o in obs])).to(device),
            )
        last = last.cpu().numpy()
        adv = np.zeros(shape, np.float32)
        gae = np.zeros(n, np.float32)
        for s in reversed(range(pc.rollout)):
            nxt = last if s == pc.rollout - 1 else value_buf[s + 1]
            live = 1.0 - done_buf[s]
            delta = reward_buf[s] + pc.gamma * nxt * live - value_buf[s]
            gae = delta + pc.gamma * pc.gae_lambda * live * gae
            adv[s] = gae
        ret = adv + value_buf

        flat = pc.rollout * n
        b_views = torch.from_numpy(views_buf.reshape(flat, *views_buf.shape[2:])).to(device)
        b_wind = torch.from_numpy(wind_buf.reshape(flat, 3)).to(device)
        b_move = torch.from_numpy(move_buf.reshape(flat)).to(device)
        b_dig = torch.from_numpy(dig_buf.reshape(flat)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(flat)).to(device)
        b_adv = torch.from_numpy(adv.reshape(flat)).to(device)
        b_ret = torch.from_numpy(ret.reshape(flat)).to(device)
        stats = []
        for _ in range(pc.epochs):
            perm = torch.from_numpy(rng.permutation(flat)).to(device)
            for k in range(0, flat, pc.minibatch):
                idx = perm[k : k + pc.minibatch]
                dm, dd, v = net.dist(b_views[idx], b_wind[idx])
                logp = dm.log_prob(b_move[idx]) + dd.log_prob(b_dig[idx])
                ratio = (logp - b_logp[idx]).exp()
                a_ = b_adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = -torch.min(ratio * a_, ratio.clamp(1 - pc.clip, 1 + pc.clip) * a_).mean()
                vf = (v - b_ret[idx]).pow(2).mean()
                ent = (dm.entropy() + dd.entropy()).mean()
                loss = pg + pc.value_coef * vf - pc.entropy * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                stats.append((pg.item(), vf.item(), ent.item()))
        recent = episode_returns[-100:]
        row = {
            "iteration": it,
            "steps": steps,
            "episodes": len(episode_returns),
            "return": float(np.mean(recent)) if recent else float("nan"),
            "saved_ha": float(np.mean(episode_saved[-100:])) if recent else float("nan"),
            "policy_loss": float(np.mean([s[0] for s in stats])),
            "value_loss": float(np.mean([s[1] for s in stats])),
            "entropy": float(np.mean([s[2] for s in stats])),
            "steps_per_s": steps / (time.perf_counter() - start),
        }
        history.append(row)
        if log and (it % 10 == 0 or it == iterations - 1):
            log(
                f"it {it:4d}  steps {steps:8d}  return {row['return']:7.1f}  "
                f"saved {row['saved_ha']:6.1f} ha  entropy {row['entropy']:.2f}  "
                f"{row['steps_per_s']:.0f} steps/s"
            )
    return net, history


def save(net: ActorCritic, path, task_config: TaskConfig, history: list[dict]) -> None:
    torch.save(
        {"state_dict": net.state_dict(), "task": asdict(task_config), "history": history}, path
    )


class PPOPolicy:
    """A trained network as a policy for :func:`simfire.rl.evaluate` (greedy by default)."""

    def __init__(self, net: ActorCritic, *, greedy: bool = True, device: str = "cpu"):
        self.net = net.to(device).eval()
        self.greedy = greedy
        self.device = torch.device(device)

    @classmethod
    def load(cls, path, **kw) -> PPOPolicy:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = ActorCritic()
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, **kw)

    def reset(self, task: FireTask) -> None:
        pass

    def act(self, task: FireTask) -> np.ndarray:
        views, wind = features(task)
        with torch.no_grad():
            move, dig, _ = self.net(
                torch.from_numpy(views).to(self.device), torch.from_numpy(wind).to(self.device)
            )
        if self.greedy:
            return np.stack([move.argmax(1).cpu().numpy(), dig.argmax(1).cpu().numpy()], 1)
        m = torch.distributions.Categorical(logits=move).sample()
        d = torch.distributions.Categorical(logits=dig).sample()
        return np.stack([m.cpu().numpy(), d.cpu().numpy()], 1)
